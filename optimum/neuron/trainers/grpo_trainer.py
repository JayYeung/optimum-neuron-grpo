from typing import Any, Iterator
from collections import defaultdict
import inspect
import os
import json
import time
import logging
from datetime import datetime
import torch
import torch_xla.core.xla_model as xm
from optimum.utils import logging as optimum_logging
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)
from neuronx_distributed.pipeline import NxDPPModel

from ..utils import is_trl_available
from ..utils.misc import is_precompilation
from .grpo_config import NeuronGRPOConfig
from .transformers import NeuronTrainer
from .trl_utils import TRL_VERSION


logger = optimum_logging.get_logger()
logger.setLevel(optimum_logging.INFO)

# Debug logger for troubleshooting collective operation issues
_debug_log_file = None
_debug_logger = None

def _setup_debug_logging(output_dir: str | None = None):
    """Setup debug logging to file for debugging Neuron collective operation issues."""
    global _debug_log_file, _debug_logger
    
    if output_dir is None:
        output_dir = os.environ.get("OUTPUT_DIR", ".")
    
    # Convert to absolute path and ensure it exists
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Get rank info for filename
    try:
        import torch.distributed as dist
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = int(os.environ.get("RANK", "0"))
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
    except:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    
    # Create separate log file per rank to avoid conflicts
    _debug_log_file = os.path.join(output_dir, f"neuron_grpo_debug_rank{rank}_{timestamp}.log")
    
    # Create debug logger that writes to file
    logger_name = f"neuron_grpo_debug_rank{rank}"
    _debug_logger = logging.getLogger(logger_name)
    _debug_logger.setLevel(logging.DEBUG)
    
    # Remove any existing handlers to avoid duplicates
    _debug_logger.handlers.clear()
    
    # File handler with immediate flush
    file_handler = logging.FileHandler(_debug_log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        '%(asctime)s [RANK:%(rank)s] %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    _debug_logger.addHandler(file_handler)
    
    # Prevent propagation to root logger
    _debug_logger.propagate = False
    
    # Wrap in adapter for rank info
    _debug_logger_adapter = logging.LoggerAdapter(_debug_logger, {"rank": str(rank)})
    
    # Write initial log entry with absolute paths for visibility
    _debug_logger_adapter.info(f"Debug logging initialized for rank {rank}, world_size {world_size}")
    _debug_logger_adapter.info(f"Output directory: {output_dir}")
    _debug_logger_adapter.info(f"Log file (absolute): {os.path.abspath(_debug_log_file)}")
    file_handler.flush()
    
    # Store the adapter
    _debug_logger = _debug_logger_adapter
    
    return _debug_log_file

def _debug_log(level: str, message: str, *args, **kwargs):
    """Debug log helper that includes rank info."""
    global _debug_logger
    if _debug_logger is None:
        # Fallback to regular logger if debug logger not set up
        if level.lower() in ["error", "critical"]:
            logger.error(message, *args, **kwargs)
        elif level.lower() == "warning":
            logger.warning(message, *args, **kwargs)
        elif level.lower() == "info":
            logger.info(message, *args, **kwargs)
        return
    
    try:
        import torch.distributed as dist
        rank = str(dist.get_rank() if dist.is_initialized() else os.environ.get("RANK", "0"))
    except:
        rank = str(os.environ.get("RANK", "0"))
    
    # Update rank in adapter context
    if isinstance(_debug_logger, logging.LoggerAdapter):
        _debug_logger.extra["rank"] = rank
    
    kwargs["extra"] = {"rank": rank}
    log_method = getattr(_debug_logger, level.lower(), _debug_logger.debug)
    try:
        log_method(message, *args, **kwargs)
        # Force flush to ensure logs are written immediately
        for handler in _debug_logger.logger.handlers:
            if isinstance(handler, logging.FileHandler):
                handler.flush()
    except Exception as e:
        # Fallback to regular logger if debug logging fails
        logger.warning(f"Debug logging failed: {e}, message: {message}")
        logger.info(message, *args, **kwargs)


if is_trl_available():
    import trl.trainer.utils
    
    def safe_nanmin(tensor: torch.Tensor) -> torch.Tensor:
        """XLA-compatible nanmin that handles empty tensors."""
        if tensor.numel() == 0:
            return torch.tensor(float('nan'), device=tensor.device)
        return torch.min(tensor)
    
    def safe_nanmax(tensor: torch.Tensor) -> torch.Tensor:
        """XLA-compatible nanmax that handles empty tensors."""
        if tensor.numel() == 0:
            return torch.tensor(float('nan'), device=tensor.device)
        return torch.max(tensor)
    
    trl.trainer.utils.nanmin = safe_nanmin
    trl.trainer.utils.nanmax = safe_nanmax
    
    from trl import GRPOConfig, GRPOTrainer
    from trl.data_utils import is_conversational
    from trl.trainer.utils import (
        split_tensor_dict,
        shuffle_sequence_dict,
        selective_log_softmax,
        entropy_from_logits,
    )
    _GRPO = GRPOTrainer
else:
    class GRPOTrainer:
        pass
    class GRPOConfig:
        pass
    _GRPO = None


def identity(x):
    return x


def pad_to_neuron_sequence_length(tensor: torch.Tensor, pad_value: int, debug_name: str | None = None) -> torch.Tensor:
    """Pad tensor to be a multiple of 2048 for Neuron flash attention."""
    NEURON_SEQ_LENGTH_MULTIPLE = 2048
    seq_len = tensor.size(1)
    original_shape = tensor.shape
    original_device = tensor.device
    
    if seq_len % NEURON_SEQ_LENGTH_MULTIPLE == 0:
        if debug_name:
            _debug_log("debug", f"[PAD] {debug_name}: shape {original_shape} already multiple of 2048, no padding needed (device={original_device})")
        return tensor
    
    pad_length = NEURON_SEQ_LENGTH_MULTIPLE - (seq_len % NEURON_SEQ_LENGTH_MULTIPLE)
    if tensor.dim() == 2:
        padded = torch.nn.functional.pad(tensor, (0, pad_length), value=pad_value)
    elif tensor.dim() == 3:
        padded = torch.nn.functional.pad(tensor, (0, 0, 0, pad_length), value=pad_value)
    else:
        raise ValueError(f"Unsupported tensor dimension: {tensor.dim()}")
    
    if debug_name:
        _debug_log("debug", f"[PAD] {debug_name}: shape {original_shape} -> {padded.shape} (padded {pad_length}, device={original_device}->{padded.device})")
    
    return padded


def neuron_pad_list(tensors: list[torch.Tensor], target_length: int, pad_value: int, pad_side: str = "right") -> torch.Tensor:
    """
    Pad a list of tensors to a fixed target length (not batch max).
    This ensures consistent shapes across ranks for Neuron compilation.
    
    Args:
        tensors: List of 1D tensors to pad
        target_length: Target sequence length (should be multiple of 2048)
        pad_value: Value to use for padding
        pad_side: 'left' or 'right'
    
    Returns:
        2D tensor of shape (batch_size, target_length)
    """
    try:
        import torch.distributed as dist
        rank = dist.get_rank() if dist.is_initialized() else 0
    except:
        rank = 0
    
    if not tensors:
        _debug_log("debug", f"[NEURON_PAD_LIST] Rank {rank}: Empty tensor list")
        return torch.empty((0, target_length), dtype=torch.long)
    
    # Validate input dimensions
    for i, t in enumerate(tensors):
        if len(t.shape) != 1:
            _debug_log("error", f"[NEURON_PAD_LIST] Rank {rank}: Tensor {i} has shape {t.shape}, expected 1D")
            raise ValueError(f"Expected 1D tensors, got {t.shape} for tensor {i}")
    
    batch_size = len(tensors)
    max_actual_len = max(t.shape[0] for t in tensors)
    
    _debug_log("debug", f"[NEURON_PAD_LIST] Rank {rank}: Padding {batch_size} tensors, max_len={max_actual_len}, target={target_length}, pad_side={pad_side}")
    
    # Ensure target_length is >= actual max to avoid truncation
    if target_length < max_actual_len:
        _debug_log("warning", f"[NEURON_PAD_LIST] Rank {rank}: target_length {target_length} < max_actual_len {max_actual_len}, using max_actual_len")
        target_length = max_actual_len
        # Round up to multiple of 2048
        if target_length % 2048 != 0:
            target_length = ((target_length // 2048) + 1) * 2048
            _debug_log("debug", f"[NEURON_PAD_LIST] Rank {rank}: Adjusted target_length to {target_length}")
    
    # Create output tensor
    dtype = tensors[0].dtype
    device = tensors[0].device
    padded = torch.full((batch_size, target_length), pad_value, dtype=dtype, device=device)
    
    # Copy data
    for i, t in enumerate(tensors):
        if pad_side == "right":
            padded[i, :t.shape[0]] = t
        else:  # left
            padded[i, -t.shape[0]:] = t
    
    _debug_log("debug", f"[NEURON_PAD_LIST] Rank {rank}: Padded to shape {padded.shape}")
    
    return padded


class NeuronGRPOTrainer(NeuronTrainer):
    """
    GRPO Trainer for Neuron/Trainium devices.
    
    Key adaptations for Neuron:
    1. Generator model loads before distributed training
    2. Tensors kept on CPU for tokenizer operations
    3. XLA-compatible gathering for logging
    4. Sequence padding for Neuron flash attention
    """

    def __init__(
        self,
        model: PreTrainedModel | torch.nn.Module | str,
        args: GRPOConfig | None = None,
        data_collator: Any | None = None,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        callbacks: list | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, Any] = (None, None),
        optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, Any]] | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        reward_funcs = None,
        **kwargs,
    ):
        if not is_trl_available(required_version=TRL_VERSION):
            raise RuntimeError(f"Using NeuronGRPOTrainer requires trl=={TRL_VERSION}.")

        # Extract model name
        if isinstance(model, str):
            self.model_name_or_path = model
        else:
            self.model_name_or_path = getattr(getattr(model, "config", None), "_name_or_path", None)
        
        if not self.model_name_or_path:
            raise ValueError(
                "NeuronGRPOTrainer requires a model ID string. "
                "Pass the model as: model='Qwen/Qwen2-0.5B-Instruct'"
            )

        # Setup args
        args_is_none = args is None
        if args is None:
            args = NeuronGRPOConfig(output_dir="tmp_trainer")
        elif args.__class__.__name__ == "NeuronTrainingArguments":
            args_as_dict = args.to_dict()
            args_as_dict.update({k: getattr(args, k) for k in args_as_dict.keys() if k.endswith("_token")})
            args = NeuronGRPOConfig(**args_as_dict)

        # Set GRPO params early
        self.max_prompt_length = getattr(args, "max_prompt_length", 512)
        self.max_completion_length = getattr(args, "max_completion_length", 128)
        self.num_generations = getattr(args, "num_generations", 1)
        self.temperature = getattr(args, "temperature", 1.0)
        self.top_p = getattr(args, "top_p", 1.0)
        self.top_k = getattr(args, "top_k", None)
        
        if isinstance(model, PreTrainedModel):
            self.model_kwarg_keys = inspect.signature(model.forward).parameters.keys()
        else:
            self.model_kwarg_keys = set()
        
        # Ensure ref model will default to the same source as policy if not set
        try:
            if getattr(args, "ref_model_name_or_path", None) is None:
                # Prefer explicit string id, else try model.name_or_path, else config._name_or_path
                if isinstance(model, str):
                    policy_id = model
                else:
                    policy_id = getattr(model, "name_or_path", None)
                    if policy_id is None:
                        policy_id = getattr(getattr(model, "config", None), "_name_or_path", None)
                if policy_id is not None:
                    setattr(args, "ref_model_name_or_path", policy_id)
        except Exception:
            pass

        # Load generator model before distributed setup
        logger.info("[PRE-INIT] Loading generator model before distributed setup...")
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        self._generator_tokenizer = processing_class or tokenizer or AutoTokenizer.from_pretrained(
            self.model_name_or_path
        )
        
        self.generator_model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        
        # Keep generator on CPU for simplicity and XLA compatibility
        generator_device = getattr(args, "generator_device", "cpu")
        if generator_device == "cuda" and torch.cuda.is_available():
            self.generator_model = self.generator_model.to("cuda")
            logger.info("[PRE-INIT] Generator on CUDA")
        else:
            self.generator_model = self.generator_model.to("cpu")
            logger.info("[PRE-INIT] Generator on CPU")
        
        self.generator_model.eval()
        
        generation_kwargs = {
            "max_new_tokens": self.max_completion_length,
            "do_sample": True,
            "pad_token_id": self._generator_tokenizer.pad_token_id,
            "eos_token_id": self._generator_tokenizer.eos_token_id,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if self.top_k is not None:
            generation_kwargs["top_k"] = self.top_k
        self.generation_config = GenerationConfig(**generation_kwargs)
        
        logger.info("[PRE-INIT] Generator model ready")
        
        if args_is_none:
            log_level = args.get_process_log_level()
            logging.set_verbosity(log_level)
            logging.warning(f"No `GRPOConfig` passed, using `output_dir={args.output_dir}`.")

        if data_collator is None:
            data_collator = identity

        # Plumb through externally provided reference model if any
        ref_model = kwargs.pop("ref_model", None)

        logger.info("[__INIT__] Begin INIT")
        logger.info(f"[__INIT__] Before Super Init: {ref_model = }")

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class if tokenizer is None else tokenizer,
            callbacks=callbacks,
            optimizers=optimizers,
            optimizer_cls_and_kwargs=optimizer_cls_and_kwargs,
        )
        
        # Register external reference model if provided (frozen, not prepared by accelerator)
        logger.info(f"[__INIT__] After Super Init, calling _maybe_init_reference_model")
        self._maybe_init_reference_model(ref_model)
        logger.info(f"[__INIT__] After Ref Model init")
        
        
        # Set model_kwarg_keys after model is prepared
        if hasattr(self, 'model') and self.model is not None:
            model_to_check = self.model
            if isinstance(model_to_check, NxDPPModel):
                model_to_check = model_to_check.module if hasattr(model_to_check, 'module') else model_to_check
            elif hasattr(model_to_check, 'get_base_model'):
                model_to_check = model_to_check.get_base_model()
            
            self.model_kwarg_keys = inspect.signature(model_to_check.forward).parameters.keys()

        # GRPO-specific attributes from config (extract all potential attributes from args)
        self.repetition_penalty = getattr(self.args, "repetition_penalty", None)
        self.min_p = getattr(self.args, "min_p", None)
        self.chat_template_kwargs = getattr(self.args, "chat_template_kwargs", {}) or {}
        self.loss_type = getattr(self.args, "loss_type", "grpo")
        self.mask_truncated_completions = getattr(self.args, "mask_truncated_completions", True)
        self.top_entropy_quantile = getattr(self.args, "top_entropy_quantile", 1.0)
        self.beta = getattr(self.args, "beta", 0.0)
        
        # Epsilon parameters
        self.epsilon_low = getattr(self.args, "epsilon", 0.2)
        _eps_high = getattr(self.args, "epsilon_high", None)
        self.epsilon_high = _eps_high if _eps_high is not None else self.epsilon_low
        
        # Additional GRPO config attributes that TRL might expect (always set with defaults)
        common_grpo_attrs = {
            "alpha": 0.0,
            "gamma": 1.0,
            "cliprange": 0.2,
            "cliprange_value": 0.2,
            "vf_coef": 0.1,
            "ref_free": False,
            "importance_sampling_level": "token",
        }
        for attr, default_value in common_grpo_attrs.items():
            setattr(self, attr, getattr(self.args, attr, default_value))
        
        # Reference model is registered by base trainer when provided; do not initialize here

        self.mode = "train"
        
        # TRL compatibility attributes
        self.processing_class = self._generator_tokenizer
        self.pad_token_id = self._generator_tokenizer.pad_token_id
        self.eos_token_id = self._generator_tokenizer.eos_token_id
        self.model_wrapped = self.model
        
        # Metrics tracking
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        
        # Generation buffer for batching
        self._buffered_inputs = None
        self._buffer_index = 0
        self._generation_step_counter = 0
        
        # Store reward functions
        self.reward_funcs = reward_funcs or []
        
        # vLLM flags (not used in Neuron but kept for TRL compatibility)
        self.use_vllm = False
        self.vllm_importance_sampling_correction = False
        self.use_transformers_paged = False
        
        # TRL's GRPO trainer uses this for generation frequency
        self.num_iterations = self.args.gradient_accumulation_steps
        
        # JSONL metrics logger - separate file per run with timestamp
        self._jsonl_log_file = None
        self._is_precompilation = is_precompilation()
        if hasattr(self.args, 'output_dir') and self.args.output_dir:
            os.makedirs(self.args.output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"grpo_metrics_{timestamp}.jsonl"
            self._jsonl_log_file = os.path.join(self.args.output_dir, filename)
        self._step_start_time = None
        
        # Setup debug logging for troubleshooting
        debug_log_file = _setup_debug_logging(
            self.args.output_dir if hasattr(self.args, 'output_dir') and self.args.output_dir else None
        )
        debug_log_dir = os.path.dirname(os.path.abspath(debug_log_file))
        logger.info(f"Debug logging enabled: {debug_log_file}")
        logger.info(f"Debug log directory: {debug_log_dir}")
        _debug_log("info", f"[__INIT__] NeuronGRPOTrainer initialization complete")
        _debug_log("info", f"[__INIT__] Model: {self.model_name_or_path}")
        _debug_log("info", f"[__INIT__] DP size: {getattr(self.args, 'dp_size', 'N/A')}")
        _debug_log("info", f"[__INIT__] TP size: {getattr(self.args, 'tp_size', 'N/A')}")
        
        if self._is_precompilation:
            logger.warning(
                "⚠️  Running in NEURON_EXTRACT_GRAPHS_ONLY=1 mode (precompilation). "
                "Metrics may be inaccurate as computations are stubbed for graph extraction. "
                "Generation may produce dummy/placeholder outputs. "
                "This mode is for compilation, not actual training. "
                "Remove NEURON_EXTRACT_GRAPHS_ONLY=1 for real training metrics."
            )
            
    def _maybe_init_reference_model(self, ref_model: PreTrainedModel):
        """Register an externally provided reference model.

        The reference model is frozen, kept out of optimizer/scheduler, and not wrapped by the accelerator.
        Device placement defaults to the policy model's device unless overridden by args.ref_model_device.
        """
        # Default to no reference model
        self.ref_model = None

        logger.info(f"[REF_MODEL] _maybe_init_reference_model called with ref_model={ref_model}")

        # If no external ref model is provided, try to instantiate from same source as policy.
        if ref_model is None:
            model_id = getattr(self.args, "ref_model_name_or_path", None)
            if model_id is None:
                # Try read from policy model config
                try:
                    model_id = getattr(getattr(self.model, "config", None), "_name_or_path", None)
                except Exception:
                    model_id = None
            if model_id is not None:
                # Determine dtype to mirror policy unless overridden
                try:
                    policy_dtype = next(self.model.parameters()).dtype
                except Exception:
                    policy_dtype = torch.float32
                ref_dtype = getattr(self.args, "ref_model_dtype", None) or policy_dtype
                try:
                    ref_model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        torch_dtype=ref_dtype,
                        low_cpu_mem_usage=True,
                    )
                except Exception as e:
                    logger.info(f"[REF_MODEL] Could not load reference model from {model_id}: {e}")
                    ref_model = None
            else:
                ref_model = None

        logger.info(f"[REF_MODEL] Using model_id={model_id}")
        # Freeze and set eval mode
        try:
            ref_model.requires_grad_(False)
        except Exception:
            pass
        try:
            ref_model.eval()
        except Exception:
            pass

        # Decide placement
        device = xm.xla_device()

        try:
            current_device = next(ref_model.parameters()).device
        except Exception:
            current_device = None

        if current_device != device:
            ref_model = ref_model.to(device)

        # Log concise device/dtype for ref model
        try:
            dtype = next(ref_model.parameters()).dtype
            logger.info(f"[REF_MODEL] Registered on device={device}, dtype={dtype}")
        except Exception:
            logger.info(f"[REF_MODEL] Registered on device={device}")

        self.ref_model = ref_model

    def _generate_single_turn(self, prompts, images=None):
        """Override to use CPU generator model for XLA compatibility."""
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
        except:
            rank = 0
        
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Starting, {len(prompts)} prompts")
        
        generator_device = next(self.generator_model.parameters()).device
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Generator device: {generator_device}")
        
        # Deduplicate prompts (RepeatSampler duplicates them num_generations times)
        if len(prompts) >= self.num_generations:
            unique_prompts = prompts[::self.num_generations]
            num_unique = len(unique_prompts)
            expected_total = num_unique * self.num_generations
            if expected_total != len(prompts):
                logger.warning(
                    f"Prompt structure mismatch: expected {expected_total}, got {len(prompts)}. "
                    "Generating once per prompt."
                )
                unique_prompts = prompts
                num_unique = len(unique_prompts)
        else:
            unique_prompts = prompts
            num_unique = len(unique_prompts)
        
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: {num_unique} unique prompts, num_generations={self.num_generations}")
        
        processor_kwargs = {
            "return_tensors": "pt",
            "padding": "max_length",
            "padding_side": "left",
            "max_length": self.max_prompt_length,
            "truncation": True,
            "add_special_tokens": False,
        }
        
        # Apply chat template if available (required for Qwen-like models)
        has_chat_template = hasattr(self._generator_tokenizer, 'apply_chat_template')
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: has_chat_template={has_chat_template}")
        
        if has_chat_template:
            try:
                if is_conversational({"prompt": unique_prompts[0]}):
                    _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Using conversational chat template")
                    generate_inputs = self._generator_tokenizer.apply_chat_template(
                        conversation=unique_prompts,
                        **processor_kwargs,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        **self.chat_template_kwargs,
                    )
                elif hasattr(self._generator_tokenizer, 'chat_template') and self._generator_tokenizer.chat_template:
                    _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Using chat_template")
                    formatted_prompts = []
                    for prompt in unique_prompts:
                        formatted = self._generator_tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        formatted_prompts.append(formatted)
                    generate_inputs = self._generator_tokenizer(text=formatted_prompts, **processor_kwargs)
                else:
                    _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: No chat_template, using plain tokenization")
                    generate_inputs = self._generator_tokenizer(text=unique_prompts, **processor_kwargs)
            except Exception as e:
                logger.warning(f"Chat template failed, using plain tokenization: {e}")
                _debug_log("warning", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Chat template failed: {e}")
                generate_inputs = self._generator_tokenizer(text=unique_prompts, **processor_kwargs)
        else:
            _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: No chat template available, using plain tokenization")
            generate_inputs = self._generator_tokenizer(text=unique_prompts, **processor_kwargs)
        
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Tokenization complete, input_ids shape: {generate_inputs['input_ids'].shape}")
        
        generate_inputs = {
            k: v.to(generator_device) if isinstance(v, torch.Tensor) else v 
            for k, v in generate_inputs.items()
        }
        
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Moved to generator_device={generator_device}")
        
        all_prompt_completion_ids = []
        all_prompt_ids = []
        all_prompt_mask = []
        
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Starting generation loop")
        
        with torch.no_grad():
            for prompt_idx in range(num_unique):
                # Extract single prompt inputs
                single_input_ids = generate_inputs["input_ids"][prompt_idx:prompt_idx+1]
                single_attention_mask = generate_inputs["attention_mask"][prompt_idx:prompt_idx+1]
                
                prompt_length = single_input_ids.size(1)
                _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Prompt {prompt_idx}/{num_unique}, length={prompt_length}")
                
                for gen_idx in range(self.num_generations):
                    _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Generation {gen_idx}/{self.num_generations}")
                    prompt_completion_ids = self.generator_model.generate(
                        input_ids=single_input_ids,
                        attention_mask=single_attention_mask,
                        max_new_tokens=self.max_completion_length,
                        pad_token_id=self.pad_token_id,
                        eos_token_id=self.eos_token_id,
                        do_sample=self.generation_config.do_sample,
                        temperature=self.generation_config.temperature,
                        top_p=self.generation_config.top_p,
                        top_k=self.generation_config.top_k,
                    )
                    
                    all_prompt_completion_ids.append(prompt_completion_ids.cpu())
                    all_prompt_ids.append(single_input_ids.cpu())
                    all_prompt_mask.append(single_attention_mask.cpu())
                    _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Generation {gen_idx} completed, output length={prompt_completion_ids.size(1)}")
        
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Generation loop completed")
        
        # Stack all generations
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: About to cat {len(all_prompt_completion_ids)} tensors")
        prompt_completion_ids = torch.cat(all_prompt_completion_ids, dim=0)
        prompt_ids = torch.cat(all_prompt_ids, dim=0)
        prompt_mask = torch.cat(all_prompt_mask, dim=0)
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Cat complete, prompt_completion_ids shape: {prompt_completion_ids.shape}")
        
        prompt_length = prompt_ids.size(1)
        completion_ids = prompt_completion_ids[:, prompt_length:]
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Sliced completions, shape: {completion_ids.shape}")
        
        if prompt_completion_ids.size(1) < prompt_length:
            raise ValueError(
                f"prompt_completion_ids length ({prompt_completion_ids.size(1)}) < prompt_length ({prompt_length})"
            )
        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), completion_ids.size(1), dtype=torch.long)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        
        sequence_indices = torch.arange(completion_ids.size(1)).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        
        # Convert to Python lists
        prompt_ids_list = []
        completion_ids_list = []
        
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: Starting list conversion, {len(prompt_ids)} items")
        
        for p, pm, c, cm in zip(prompt_ids, prompt_mask, completion_ids, completion_mask):
            valid_prompt_tokens = p[pm.bool()]
            valid_completion_tokens = c[cm.bool()]
            prompt_ids_list.append(valid_prompt_tokens.tolist())
            completion_ids_list.append(valid_completion_tokens.tolist())
        
        _debug_log("debug", f"[_GENERATE_SINGLE_TURN] Rank {rank}: List conversion complete, returning")
        
        return prompt_ids_list, completion_ids_list, None, {}
    
    def _generate(self, prompts, images=None):
        """
        Override TRL's _generate to avoid accelerator.gather() on CPU tensors.
        
        TRL's _generate calls accelerator.gather() on CPU tensors which hangs on Neuron/XLA.
        This implementation computes metrics locally without cross-rank gathering.
        
        Returns:
            tuple: (prompt_ids, completion_ids, total_completion_tokens, logprobs, forward_kwargs)
        """
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
        except:
            rank = 0
        
        _debug_log("debug", f"[_GENERATE] Rank {rank}: Starting generation for {len(prompts)} prompts")
        
        mode = "train" if self.model.training else "eval"
        
        # Call our custom _generate_single_turn
        prompt_ids, completion_ids, logprobs, forward_kwargs = self._generate_single_turn(prompts, images)
        
        _debug_log("debug", f"[_GENERATE] Rank {rank}: _generate_single_turn returned {len(prompt_ids)} sequences")
        
        # Compute lengths locally (no gathering - each rank tracks its own)
        prompt_lengths = [len(ids) for ids in prompt_ids]
        completion_lengths = [len(ids) for ids in completion_ids]
        
        total_prompt_tokens = sum(prompt_lengths)
        total_completion_tokens = sum(completion_lengths)
        
        _debug_log("debug", f"[_GENERATE] Rank {rank}: total_prompt_tokens={total_prompt_tokens}, total_completion_tokens={total_completion_tokens}")
        
        # Log metrics locally (no cross-rank aggregation)
        if mode == "train":
            self.state.num_input_tokens_seen += (total_prompt_tokens + total_completion_tokens)
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]
        
        # Log completion length statistics (local to this rank)
        if completion_lengths:
            import statistics
            self._metrics[mode]["completions/mean_length"].append(statistics.mean(completion_lengths))
            self._metrics[mode]["completions/min_length"].append(min(completion_lengths))
            self._metrics[mode]["completions/max_length"].append(max(completion_lengths))
            
            # Identify truncated sequences
            eos_and_pad = [self.eos_token_id, self.pad_token_id]
            is_truncated = [ids[-1] not in eos_and_pad for ids in completion_ids]
            truncated_count = sum(is_truncated)
            self._metrics[mode]["completions/clipped_ratio"].append(truncated_count / len(completion_ids))
            
            # Terminated (non-truncated) sequence lengths
            term_completion_lengths = [length for length, truncated in zip(completion_lengths, is_truncated) if not truncated]
            if term_completion_lengths:
                self._metrics[mode]["completions/mean_terminated_length"].append(statistics.mean(term_completion_lengths))
                self._metrics[mode]["completions/min_terminated_length"].append(min(term_completion_lengths))
                self._metrics[mode]["completions/max_terminated_length"].append(max(term_completion_lengths))
            else:
                # Edge case: all sequences truncated
                self._metrics[mode]["completions/mean_terminated_length"].append(0.0)
                self._metrics[mode]["completions/min_terminated_length"].append(0.0)
                self._metrics[mode]["completions/max_terminated_length"].append(0.0)
        
        _debug_log("debug", f"[_GENERATE] Rank {rank}: Metrics logged, returning 5 values")
        
        return prompt_ids, completion_ids, total_completion_tokens, logprobs, forward_kwargs
    
    def _generate_and_score_completions(
        self, inputs: list[dict[str, Any]]
    ) -> dict[str, torch.Tensor | Any]:
        """
        Override to create tensors on CPU for XLA compatibility.
        This avoids the device property issue and ensures tokenizer compatibility.
        """
        # Always use CPU for tensor creation to avoid XLA issues with tokenizer
        device = torch.device("cpu")
        mode = "train" if self.model.training else "eval"
        
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
        except:
            rank = 0
        
        prompts = [x["prompt"] for x in inputs]
        self._last_generated_prompts = prompts
        
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: About to call _generate with {len(prompts)} prompts")
        
        # Generate completions (returns lists)
        prompt_ids_list, completion_ids_list, num_items_in_batch, sampling_per_token_logps_list, extra_fields = (
            self._generate(prompts, None)
        )
        
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: _generate returned, {len(prompt_ids_list)} prompt_ids, {len(completion_ids_list)} completion_ids")
        
        # Create tensors on CPU with fixed Neuron-compatible lengths
        # Use neuron_pad_list to ensure all ranks have identical shapes
        
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: Creating tensors, {len(prompt_ids_list)} prompts")
        
        # Convert lists to tensor lists
        prompt_ids_tensors = [torch.tensor(ids, device=device) for ids in prompt_ids_list]
        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids_list]
        
        # Create masks from original 1D tensors before padding
        prompt_mask_tensors = [torch.ones_like(ids, dtype=torch.long) for ids in prompt_ids_tensors]
        completion_mask_tensors = [torch.ones_like(ids, dtype=torch.long) for ids in completion_ids_tensors]
        
        # Pad to actual max lengths (not rounded to 2048) for faster compilation
        # Then pad concatenated result to 2048 total instead of 4096
        target_prompt_length = self.max_prompt_length
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: Padding prompts to {target_prompt_length}")
        prompt_ids = neuron_pad_list(prompt_ids_tensors, target_prompt_length, self.pad_token_id, pad_side="left")
        prompt_mask = neuron_pad_list(prompt_mask_tensors, target_prompt_length, 0, pad_side="left")
        
        # Pad completions to actual max length
        target_completion_length = self.max_completion_length
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: Padding completions to {target_completion_length}")
        completion_ids = neuron_pad_list(completion_ids_tensors, target_completion_length, self.pad_token_id, pad_side="right")
        completion_mask = neuron_pad_list(completion_mask_tensors, target_completion_length, 0, pad_side="right")
        
        if sampling_per_token_logps_list is not None:
            sampling_per_token_logps = [torch.tensor(logps, device=device) for logps in sampling_per_token_logps_list]
            sampling_per_token_logps = neuron_pad_list(sampling_per_token_logps, target_completion_length, 0.0, pad_side="right")
        else:
            sampling_per_token_logps = None
        
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: prompt_ids shape: {prompt_ids.shape}, completion_ids shape: {completion_ids.shape}")
        
        # Mask truncated completions if needed - check original lists before padding
        if self.mask_truncated_completions:
            eos_and_pad = [self.eos_token_id, self.pad_token_id]
            is_truncated = torch.tensor([ids[-1] not in eos_and_pad for ids in completion_ids_list], device=device)
            completion_mask = completion_mask * (~is_truncated).unsqueeze(1).int()
        
        # Concatenate for attention mask
        prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: After concat (before final pad) - prompt_completion_ids shape: {prompt_completion_ids.shape}, attention_mask shape: {attention_mask.shape}")
        
        # Track completion length for logits extraction
        completion_length = completion_ids.size(1)
        logits_to_keep = completion_length
        
        # Pad concatenated result to 2048 total (for faster compilation)
        # Pad BEFORE completion to keep completion at the end for correct logits extraction
        # Format: [padding, prompt, completion] -> final [..., completion]
        target_total_length = 2048
        seq_len = prompt_completion_ids.size(1)
        if seq_len < target_total_length:
            pad_length = target_total_length - seq_len
            _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: Padding concatenated result from {seq_len} to {target_total_length} (padding before prompt)")
            # Pad at the beginning to keep completion at the end
            prompt_completion_ids = torch.nn.functional.pad(prompt_completion_ids, (pad_length, 0), value=self.pad_token_id)
            attention_mask = torch.nn.functional.pad(attention_mask, (pad_length, 0), value=0)
        elif seq_len > target_total_length:
            _debug_log("warning", f"[_GENERATE_AND_SCORE] Rank {rank}: Concatenated length {seq_len} > {target_total_length}, truncating from beginning")
            # Truncate from beginning to keep completion at the end
            truncate_from_start = seq_len - target_total_length
            prompt_completion_ids = prompt_completion_ids[:, truncate_from_start:]
            attention_mask = attention_mask[:, truncate_from_start:]
        
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: After final pad - prompt_completion_ids shape: {prompt_completion_ids.shape}, attention_mask shape: {attention_mask.shape}")
        _debug_log("debug", f"[_GENERATE_AND_SCORE] Rank {rank}: Completion at end, logits_to_keep={logits_to_keep}")
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size
        
        # Compute old_per_token_logps if needed (policy model logps stay on XLA)
        with torch.no_grad():
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self.args.gradient_accumulation_steps % generate_every != 0:
                old_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                    self.model,
                    prompt_completion_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                )
            else:
                old_per_token_logps = None
        
        # Compute ref_per_token_logps if reference model exists
        ref_per_token_logps = None
        if self.ref_model is not None:
            with torch.no_grad():
                ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                    self.ref_model,
                    prompt_completion_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                )
        
        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        prompts_for_rewards = [x["prompt"] for x in inputs]
        
        expected_completions = len(prompts_for_rewards)
        if len(completions) != expected_completions:
            logger.warning(
                f"[_generate_and_score_completions] Mismatch: {len(prompts_for_rewards)} prompts but {len(completions)} completions. "
                f"Expected {expected_completions}. This may indicate a data flow issue."
            )
            # Fallback: use decoded prompt_ids (may include chat template)
            prompts_decoded = self.processing_class.batch_decode(prompt_ids, skip_special_tokens=True)
            rewards = self._calculate_rewards(inputs, prompts_decoded, completions, completion_ids_list)
        else:
            rewards = self._calculate_rewards(inputs, prompts_for_rewards, completions, completion_ids_list)
        
        # Validate rewards shape before reshaping
        num_completions = len(completions)
        rewards_size = rewards.numel()
        
        if rewards_size == 0:
            raise ValueError(f"Rewards tensor is empty. Completions: {num_completions}")
        
        if rewards_size % self.num_generations != 0:
            raise ValueError(
                f"Cannot reshape rewards: size {rewards_size} is not divisible by num_generations "
                f"({self.num_generations}). Expected size: num_unique_prompts * {self.num_generations}. "
                f"Completions: {num_completions}"
            )
        
        # Compute advantages (group-relative normalization)
        num_unique_prompts = rewards_size // self.num_generations
        rewards_reshaped = rewards.view(num_unique_prompts, self.num_generations)  # (num_prompts, num_generations)
        mean_grouped_rewards = rewards_reshaped.mean(dim=1)  # (num_prompts,)
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)  # (total_samples,)
        advantages = rewards - mean_grouped_rewards
        
        original_prompts_for_debug = prompts[:len(completions)] if len(prompts) >= len(completions) else prompts
        
        # Policy model logps: XLA (preserves computation graph)
        # Ref model logps: CPU (moved to XLA in get_batch_samples when needed)
        output = {
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "prompt_mask": prompt_mask,
            "completion_mask": completion_mask,
            "prompt_completion_ids": prompt_completion_ids,
            "attention_mask": attention_mask,
            "logits_to_keep": logits_to_keep,
            "rewards": rewards,
            "advantages": advantages,
            "old_per_token_logps": old_per_token_logps,
            "sampling_per_token_logps": sampling_per_token_logps,
            "num_items_in_batch": num_items_in_batch,
            "_original_prompts": original_prompts_for_debug,
            **extra_fields,
        }
        if ref_per_token_logps is not None:
            output["ref_per_token_logps"] = ref_per_token_logps
        
        return output
    
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        """Calculate rewards using reward functions."""
        if not self.reward_funcs:
            rewards = torch.zeros(len(completions), device="cpu")
            return rewards
        
        rewards = []
        for reward_func in self.reward_funcs:
            func_rewards = reward_func(prompts, completions)
            if isinstance(func_rewards, list):
                func_rewards = torch.tensor(func_rewards, device="cpu")
            elif not isinstance(func_rewards, torch.Tensor):
                func_rewards = torch.tensor(func_rewards, device="cpu")
            rewards.append(func_rewards)
        
        # Average rewards from multiple functions
        if len(rewards) > 1:
            rewards = torch.stack(rewards).mean(dim=0)
        else:
            rewards = rewards[0]
        
        # Validate rewards shape matches completions
        expected_size = len(completions)
        actual_size = rewards.numel() if rewards.dim() == 0 else len(rewards)
        
        if actual_size != expected_size:
            raise ValueError(
                f"Rewards shape mismatch: expected {expected_size} rewards for {expected_size} completions, "
                f"but got {actual_size}. Rewards shape: {rewards.shape}, Completions: {len(completions)}"
            )
        
        # Ensure 1D tensor
        if rewards.dim() == 0:
            rewards = rewards.unsqueeze(0)
        elif rewards.dim() > 1:
            rewards = rewards.flatten()
        
        return rewards

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        token_type_ids=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Override to handle CPU->XLA tensor movement and Neuron padding."""
        # Filter out image-related parameters
        image_keys = ["pixel_values", "image_grid_thw", "num_images", "pixel_attention_mask", "image_sizes"]
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in image_keys}
        
        # Policy model: pad on CPU first, then move to XLA
        # This ensures consistent shapes across ranks before collective ops
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
        except:
            rank = 0
        
        _debug_log("debug", f"[_GET_PER_TOKEN_LOGPS] Rank {rank}: input_ids shape={input_ids.shape}, device={input_ids.device}")
        _debug_log("debug", f"[_GET_PER_TOKEN_LOGPS] Rank {rank}: attention_mask shape={attention_mask.shape}, device={attention_mask.device}")
        _debug_log("debug", f"[_GET_PER_TOKEN_LOGPS] Model device: {next(model.parameters()).device}")
        
        if input_ids.device.type != "xla":
            # Pad on CPU before XLA transfer
            input_ids_before = input_ids.shape
            attention_mask_before = attention_mask.shape
            input_ids = pad_to_neuron_sequence_length(input_ids, self.pad_token_id, "get_per_token_logps.input_ids")
            attention_mask = pad_to_neuron_sequence_length(attention_mask, 0, "get_per_token_logps.attention_mask")
            _debug_log("debug", f"[_GET_PER_TOKEN_LOGPS] Rank {rank}: After CPU pad - input_ids: {input_ids_before}->{input_ids.shape}, mask: {attention_mask_before}->{attention_mask.shape}")
            
            # Now move padded tensors to XLA
            xla_device = xm.xla_device()
            input_ids_padded = input_ids.to(xla_device)
            attention_mask_padded = attention_mask.to(xla_device)
            _debug_log("debug", f"[_GET_PER_TOKEN_LOGPS] Rank {rank}: Moved to XLA - input_ids: {input_ids_padded.shape}, mask: {attention_mask_padded.shape}")
        else:
            # Already on XLA, pad in place
            xla_device = xm.xla_device()
            input_ids_before = input_ids.shape
            attention_mask_before = attention_mask.shape
            input_ids_padded = pad_to_neuron_sequence_length(input_ids, self.pad_token_id, "get_per_token_logps.input_ids.xla")
            attention_mask_padded = pad_to_neuron_sequence_length(attention_mask, 0, "get_per_token_logps.attention_mask.xla")
            _debug_log("debug", f"[_GET_PER_TOKEN_LOGPS] Rank {rank}: Padded on XLA - input_ids: {input_ids_before}->{input_ids_padded.shape}, mask: {attention_mask_before}->{attention_mask_padded.shape}")
        
        # Move other tensors to XLA if present
        xla_kwargs = {}
        if token_type_ids is not None:
            if token_type_ids.device.type != "xla":
                # Pad on CPU first
                token_type_ids = pad_to_neuron_sequence_length(token_type_ids, 0)
                xla_kwargs["token_type_ids"] = token_type_ids.to(xla_device)
            else:
                xla_kwargs["token_type_ids"] = pad_to_neuron_sequence_length(token_type_ids, 0)
        
        xla_kwargs.update(filtered_kwargs)
        
        logps, entropies = _GRPO._get_per_token_logps_and_entropies(
            self,
            model,
            input_ids_padded,
            attention_mask_padded,
            logits_to_keep,
            batch_size=batch_size,
            compute_entropy=compute_entropy,
            **xla_kwargs,
        )
        
        # Defensive checks to avoid variant proliferation
        try:
            total_len = input_ids_padded.size(1)
            if total_len != 2048:
                _debug_log("warning", f"[_GET_PER_TOKEN_LOGPS] Total seq length {total_len} != 2048; this may create new graph variants")
            ltk = int(logits_to_keep)
        except Exception:
            total_len = input_ids_padded.shape[-1]
            ltk = int(logits_to_keep) if not isinstance(logits_to_keep, torch.Tensor) else int(logits_to_keep.item())
        
        # Keep on XLA to preserve computation graph (CPU->XLA move breaks gradients)
        # Slice the LAST logits_to_keep tokens to align with completion-only scoring
        logps_trimmed = logps[:, -ltk:]
        entropies_trimmed = entropies[:, -ltk:] if entropies is not None else None
        
        return logps_trimmed, entropies_trimmed

    def _compute_loss(self, model: torch.nn.Module, inputs: dict[str, Any]):
        """
        Override TRL's _compute_loss to ensure tensor consistency for Neuron compilation.
        
        Ensures:
        1. All tensors are on XLA device
        2. Sequence tensors have consistent shapes across ranks (padding to 2048)
        
        Note: We do NOT call mark_step here to avoid creating graph boundaries that
        might separate collective operations. The mark_step should be handled by
        the caller or Neuron's backend to keep related operations in the same graph.
        """
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
            world_size = dist.get_world_size() if dist.is_initialized() else 1
        except:
            rank = 0
            world_size = 1
        
        _debug_log("info", f"[_COMPUTE_LOSS] Rank {rank}: Starting loss computation")
        _debug_log("debug", f"[_COMPUTE_LOSS] Rank {rank}: Input keys: {list(inputs.keys())}")
        
        xla_device = xm.xla_device()
        synced_inputs = {}
        
        # Ensure tensor device placement and shape consistency
        for key, val in inputs.items():
            if isinstance(val, torch.Tensor):
                original_shape = val.shape
                original_device = val.device
                
                # Move to XLA if not already there
                if val.device.type != "xla":
                    _debug_log("debug", f"[_COMPUTE_LOSS] Rank {rank}: {key} moving from {original_device} to XLA, shape: {original_shape}")
                    val = val.to(xla_device)
                else:
                    _debug_log("debug", f"[_COMPUTE_LOSS] Rank {rank}: {key} already on XLA, shape: {original_shape}")
                
                # Only pad concatenated inputs to fixed 2048; do NOT pad parts here
                # Padding prompt_ids/completion_ids here would cause TRL to build a longer
                # concatenation path (e.g., 4096), creating shape mismatch with old_per_token_logps.
                if key in ["prompt_completion_ids", "attention_mask"]:
                    pad_val = self.pad_token_id if "ids" in key else 0
                    val_before_pad = val.shape
                    val = pad_to_neuron_sequence_length(val, pad_val, debug_name=f"_compute_loss.{key}")
                    if val.shape != val_before_pad:
                        _debug_log("info", f"[_COMPUTE_LOSS] Rank {rank}: {key} padded {val_before_pad} -> {val.shape}")
                    else:
                        _debug_log("debug", f"[_COMPUTE_LOSS] Rank {rank}: {key} shape unchanged {val.shape}")
                
                synced_inputs[key] = val
                _debug_log("debug", f"[_COMPUTE_LOSS] Rank {rank}: {key} final shape: {val.shape}, device: {val.device}")
            else:
                synced_inputs[key] = val
        
        # Log shape consistency across ranks for critical tensors
        critical_keys = ["prompt_completion_ids", "attention_mask"]
        for key in critical_keys:
            if key in synced_inputs and isinstance(synced_inputs[key], torch.Tensor):
                shape_str = str(synced_inputs[key].shape)
                _debug_log("info", f"[_COMPUTE_LOSS] Rank {rank}: {key} shape={shape_str}")
        
        # Keep part tensors present for TRL, but ensure we did NOT pad them to 2048 above.
        # This avoids 4096-length concatenations while satisfying TRL's expectations.

        # Lightweight shape check to prevent silent mismatches
        if "old_per_token_logps" in synced_inputs and "logits_to_keep" in synced_inputs:
            try:
                old_shape = synced_inputs["old_per_token_logps"].shape
                ltk = int(synced_inputs["logits_to_keep"])  # expected completion length
                if old_shape[-1] != ltk:
                    _debug_log("error", f"[_COMPUTE_LOSS] Rank {rank}: old_per_token_logps last dim {old_shape[-1]} != logits_to_keep {ltk}")
                    raise RuntimeError(
                        f"old_per_token_logps last dim ({old_shape[-1]}) must equal logits_to_keep ({ltk})"
                    )
            except Exception as _:
                # If shapes are dynamic types, skip the assert
                pass

        _debug_log("info", f"[_COMPUTE_LOSS] Rank {rank}: Calling TRL's _compute_loss")
        
        # Call TRL's loss computation
        # If TRL uses collective operations, Neuron's XLA backend (configured via
        # torch.distributed.init_process_group(backend="xla")) should handle them
        # with proper replica groups automatically
        try:
            loss = _GRPO._compute_loss(self, model, synced_inputs)
            _debug_log("info", f"[_COMPUTE_LOSS] Rank {rank}: Loss computation completed, loss shape: {loss.shape if hasattr(loss, 'shape') else 'scalar'}")
        except Exception as e:
            _debug_log("error", f"[_COMPUTE_LOSS] Rank {rank}: Error in loss computation: {e}")
            _debug_log("error", f"[_COMPUTE_LOSS] Rank {rank}: Input shapes: {[(k, v.shape if isinstance(v, torch.Tensor) else type(v)) for k, v in synced_inputs.items()]}")
            raise
        
        return loss

    def _set_signature_columns_if_needed(self):
        """Override to set GRPO-specific signature columns."""
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def get_batch_samples(
        self,
        epoch_iterator: Iterator,
        num_batches: int,
        device: torch.device | None = None,
        prefetch_size: int | None = None,
    ) -> tuple[list[dict[str, Any]], int | torch.Tensor | None]:
        """Override to handle GRPO generation and buffering logic."""
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
        except:
            rank = 0
        
        generate_every = self.args.steps_per_generation * self.num_iterations
        if self._generation_step_counter % generate_every == 0 or self._buffered_inputs is None:
            total_batches_needed = self.args.steps_per_generation
            raw_batches = []
            
            for _ in range(total_batches_needed):
                try:
                    batch = next(epoch_iterator)
                    raw_batches.append(batch)
                except StopIteration:
                    break
            
            if not raw_batches:
                return [], None
            
            raw_samples = []
            for batch in raw_batches:
                if isinstance(batch, list):
                    raw_samples.extend(batch)
                else:
                    raw_samples.append(batch)
            
            _debug_log("info", f"[GET_BATCH_SAMPLES] Rank {rank}: Starting generation for {len(raw_samples)} samples")
            
            try:
                generation_batch = self._generate_and_score_completions(raw_samples)
                _debug_log("info", f"[GET_BATCH_SAMPLES] Rank {rank}: Generation completed, keys: {list(generation_batch.keys())}")
                
                # Log tensor shapes to verify consistency
                for key, val in generation_batch.items():
                    if isinstance(val, torch.Tensor):
                        _debug_log("debug", f"[GET_BATCH_SAMPLES] Rank {rank}: {key} shape={val.shape}, device={val.device}")
            except Exception as e:
                _debug_log("error", f"[GET_BATCH_SAMPLES] Rank {rank}: Generation failed: {e}")
                import traceback
                _debug_log("error", f"[GET_BATCH_SAMPLES] Rank {rank}: Traceback: {traceback.format_exc()}")
                raise
            
            # Tensors are already padded to fixed lengths in _generate_and_score_completions
            # No need to pad again here
            
            sequence_dict = {}
            scalar_dict = {}
            original_prompts_list = generation_batch.pop("_original_prompts", None)
            
            for key, val in generation_batch.items():
                if val is None:
                    scalar_dict[key] = val
                elif isinstance(val, torch.Tensor) and val.ndim >= 1:
                    sequence_dict[key] = val
                elif isinstance(val, (list, tuple)) and key != "_original_prompts":
                    sequence_dict[key] = val
                else:
                    scalar_dict[key] = val
            
            shuffled_sequences = shuffle_sequence_dict(sequence_dict)
            generation_batches = split_tensor_dict(shuffled_sequences, self.args.steps_per_generation)
            
            if original_prompts_list is not None:
                for batch in generation_batches:
                    batch["_original_prompts"] = original_prompts_list
                    batch.update(scalar_dict)
            else:
                for batch in generation_batches:
                    batch.update(scalar_dict)
            
            self._buffered_inputs = generation_batches
            self._buffer_index = 0
        
        current_batch = self._buffered_inputs[self._buffer_index]
        self._buffer_index += 1
        self._generation_step_counter += 1
        
        if self._buffer_index >= len(self._buffered_inputs):
            self._buffer_index = 0
        
        # Move tensors to XLA device for training
        if device is not None and device.type == "xla":
            _debug_log("debug", f"[GET_BATCH_SAMPLES] Rank {rank}: Moving batch to XLA device")
            for k, v in current_batch.items():
                if isinstance(v, torch.Tensor):
                    _debug_log("debug", f"[GET_BATCH_SAMPLES] Rank {rank}: {k} shape={v.shape}, device before: {v.device}")
                    current_batch[k] = v.to(device)
                    _debug_log("debug", f"[GET_BATCH_SAMPLES] Rank {rank}: {k} shape={current_batch[k].shape}, device after: {current_batch[k].device}")
        
        return [current_batch], None

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | torch.Tensor | None = None,
    ):
        """Compute GRPO loss."""
        if return_outputs:
            raise ValueError("return_outputs=True is not supported for GRPO")
        
        loss = self._compute_loss(model, inputs) 
        return loss

    def train_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        num_items_in_batch: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Training step that works with GRPO's prepared inputs."""
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
            step = getattr(self.state, 'global_step', None) if hasattr(self, 'state') else None
        except:
            rank = 0
            step = None
        
        _debug_log("info", f"[TRAIN_STEP] Rank {rank}: Starting train step {step}")
        _debug_log("debug", f"[TRAIN_STEP] Rank {rank}: Input keys: {list(inputs.keys()) if isinstance(inputs, dict) else 'N/A'}")
        
        self._step_start_time = time.time()
        manager = self.autocast_smart_context_manager()

        # Extract metrics from inputs before computation
        rewards = inputs.get("rewards")
        advantages = inputs.get("advantages")
        
        with manager:
            loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        if isinstance(model, NxDPPModel):
            self.accelerator.backward(loss)
            if self.pp_rank != self.pp_size - 1:
                dtype = torch.bfloat16 if self.args.bf16 else torch.float32
                loss = torch.tensor(0, dtype=dtype).to(xm.xla_device())
        else:
            self.accelerator.backward(loss)
        
        # Compute and log metrics
        mode = "train" if model.training else "eval"
        
        # Log loss
        if loss is not None and isinstance(loss, torch.Tensor):
            loss_item = loss.item() if loss.numel() == 1 else loss.mean().item()
            self._metrics[mode]["loss"].append(loss_item)
        
        # Log rewards statistics
        if rewards is not None and isinstance(rewards, torch.Tensor):
            if rewards.numel() > 0:
                if hasattr(self, 'accelerator') and self.accelerator is not None:
                    rewards_gathered = self.accelerator.gather(rewards)
                    rewards_for_stats = rewards_gathered.cpu()
                else:
                    rewards_for_stats = rewards.cpu() if rewards.device.type == "xla" else rewards
                
                if rewards_for_stats.numel() > 0:
                    rewards_flat = rewards_for_stats.flatten()
                    self._metrics[mode]["rewards/mean"].append(rewards_flat.mean().item())
                    self._metrics[mode]["rewards/max"].append(rewards_flat.max().item())
                    self._metrics[mode]["rewards/min"].append(rewards_flat.min().item())
                    self._metrics[mode]["rewards/std"].append(rewards_flat.std().item())
        
        # Log advantages statistics
        if advantages is not None and isinstance(advantages, torch.Tensor):
            if advantages.numel() > 0:
                if hasattr(self, 'accelerator') and self.accelerator is not None:
                    advantages_gathered = self.accelerator.gather(advantages)
                    advantages_for_stats = advantages_gathered.cpu()
                else:
                    advantages_for_stats = advantages.cpu() if advantages.device.type == "xla" else advantages
                
                if advantages_for_stats.numel() > 0:
                    advantages_flat = advantages_for_stats.flatten()
                    self._metrics[mode]["advantages/mean"].append(advantages_flat.mean().item())
                    self._metrics[mode]["advantages/max"].append(advantages_flat.max().item())
                    self._metrics[mode]["advantages/min"].append(advantages_flat.min().item())
        
        # Compute gradient norm
        grad_norm = None
        try:
            total_norm = 0.0
            param_count = 0
            for p in model.parameters():
                if p.grad is not None:
                    grad_data = p.grad.data
                    try:
                        if hasattr(grad_data, 'cpu'):
                            param_norm = grad_data.cpu().norm(2).item()
                        else:
                            param_norm = grad_data.norm(2).item()
                        total_norm += param_norm ** 2
                        param_count += 1
                    except Exception:
                        pass
            if param_count > 0:
                grad_norm = total_norm ** (1. / 2)
                self._metrics[mode]["grad_norm"].append(grad_norm)
        except Exception as e:
            logger.debug(f"Could not compute grad norm: {e}")
        
        loss_item = None
        if loss is not None and isinstance(loss, torch.Tensor):
            try:
                if hasattr(loss, 'cpu'):
                    loss_cpu = loss.cpu()
                    loss_item = loss_cpu.item() if loss_cpu.numel() == 1 else loss_cpu.mean().item()
                else:
                    loss_item = loss.item() if loss.numel() == 1 else loss.mean().item()
            except Exception:
                try:
                    loss_item = loss.item()
                except Exception:
                    loss_item = None
        
        reward_mean = None
        reward_std = None
        if rewards is not None and isinstance(rewards, torch.Tensor) and rewards.numel() > 0:
            if hasattr(self, 'accelerator') and self.accelerator is not None:
                rewards_gathered = self.accelerator.gather(rewards)
                rewards_for_stats = rewards_gathered.cpu()
            else:
                rewards_for_stats = rewards.cpu() if rewards.device.type == "xla" else rewards
            if rewards_for_stats.numel() > 0:
                rewards_flat = rewards_for_stats.flatten()
                reward_mean = rewards_flat.mean().item()
                reward_std = rewards_flat.std().item()
        
        kl_loss = None
        if mode in self._metrics and "kl" in self._metrics[mode] and len(self._metrics[mode]["kl"]) > 0:
            kl_loss = self._metrics[mode]["kl"][-1]
        
        learning_rate = None
        if hasattr(self, 'lr_scheduler') and self.lr_scheduler is not None:
            try:
                learning_rate = self.lr_scheduler.get_last_lr()[0]
            except Exception:
                pass
        
        tokens_generated = None
        if "completion_ids" in inputs:
            completion_ids = inputs["completion_ids"]
            if isinstance(completion_ids, torch.Tensor):
                tokens_generated = completion_ids.numel()
            elif isinstance(completion_ids, list):
                tokens_generated = sum(len(ids) if isinstance(ids, (list, torch.Tensor)) else 0 for ids in completion_ids)
        
        time_per_step_s = None
        if self._step_start_time is not None:
            time_per_step_s = time.time() - self._step_start_time
        
        # Log to JSONL
        if self._jsonl_log_file and hasattr(self, 'state') and self.state is not None:
            step = self.state.global_step
            epoch = getattr(self.state, 'epoch', 0.0)
            
            metrics = {
                "timestamp_iso": datetime.now().isoformat(),
                "step": step,
                "epoch": epoch,
                "grpo_loss": loss_item,
                "policy_loss": loss_item,
                "kl_loss": kl_loss,
                "reward_mean": reward_mean,
                "reward_std": reward_std,
                "grad_norm": grad_norm,
                "learning_rate": learning_rate,
                "time_per_step_s": time_per_step_s,
                "tokens_generated": tokens_generated,
                "is_precompilation": self._is_precompilation,
            }
            
            if hasattr(self, 'accelerator') and self.accelerator is not None:
                if self.accelerator.is_main_process:
                    with open(self._jsonl_log_file, 'a') as f:
                        f.write(json.dumps(metrics) + '\n')
            else:
                with open(self._jsonl_log_file, 'a') as f:
                    f.write(json.dumps(metrics) + '\n')
        
        return loss

    def train(self, resume_from_checkpoint: str | bool | None = None):
        """Use NeuronTrainer's training loop."""
        _debug_log("info", f"[TRAIN] Starting training with resume_from_checkpoint={resume_from_checkpoint}")
        try:
            result = super().train(resume_from_checkpoint=resume_from_checkpoint)
            _debug_log("info", f"[TRAIN] Training completed successfully")
            return result
        except Exception as e:
            _debug_log("error", f"[TRAIN] Training failed with error: {e}")
            _debug_log("error", f"[TRAIN] Error type: {type(e).__name__}")
            import traceback
            _debug_log("error", f"[TRAIN] Traceback: {traceback.format_exc()}")
            raise
