# 🎯 GRPO Training on GSM8K with Qwen3

This example demonstrates Group Relative Policy Optimization (GRPO) training on the GSM8K math word problems dataset using Qwen3 models on AWS Trainium.

## ✨ Features

- **GRPO Training**: Implements Group Relative Policy Optimization for learning from rewards
- **GSM8K Dataset**: Grade school math word problems requiring multi-step reasoning  
- **Answer Matching**: Extracts and compares final answers using `####` marker pattern
- **Three Configurations**: Tiny (quick test), Small (0.6B), and Large (8B) model variants
- **TRN2 Optimized**: Designed to efficiently utilize AWS trn2.48xlarge instances

## 📋 Prerequisites

- AWS Trainium instance (trn2.48xlarge recommended)
- Neuron SDK installed
- Python packages: `transformers`, `datasets`, `peft`, `trl`, `optimum-neuron`

## 📁 Files

- `grpo_qwen3_gsm8k.py` - Main training script with GRPO implementation
- `grpo_qwen3_gsm8k_tiny.sh` - Tiny configuration (quick testing)
- `grpo_qwen3_gsm8k_small.sh` - Small configuration (Qwen3-0.6B)
- `grpo_qwen3_gsm8k_large.sh` - Large configuration (Qwen3-8B)

## 🚀 Quick Start

### Tiny Configuration (Quick Test - 0.6B Model)

```bash
# Precompile (first run only)
NEURON_EXTRACT_GRAPHS_ONLY=1 ./grpo_qwen3_gsm8k_tiny.sh

# Run training
./grpo_qwen3_gsm8k_tiny.sh
```

### Small Configuration (0.6B Model)

```bash
# Precompile (first run only)
NEURON_EXTRACT_GRAPHS_ONLY=1 ./grpo_qwen3_gsm8k_small.sh

# Run training
./grpo_qwen3_gsm8k_small.sh
```

### Large Configuration (8B Model)

```bash
# Precompile (first run only)
NEURON_EXTRACT_GRAPHS_ONLY=1 ./grpo_qwen3_gsm8k_large.sh

# Run training
./grpo_qwen3_gsm8k_large.sh
```

## ⚙️ Configuration Details

### Tiny Configuration
- **Model**: Qwen/Qwen3-0.6B
- **Samples**: 100
- **Epochs**: 1
- **Batch Size**: 1 (with 4 gradient accumulation)
- **Tensor Parallel**: 8
- **Learning Rate**: 5e-5
- **Max Steps**: 10
- **Purpose**: Quick testing and compilation verification

### Small Configuration
- **Model**: Qwen/Qwen3-0.6B
- **Samples**: 100
- **Epochs**: 2
- **Batch Size**: 1 (with 8 gradient accumulation)
- **Tensor Parallel**: 8
- **Learning Rate**: 5e-5
- **Max Steps**: 100

### Large Configuration
- **Model**: Qwen/Qwen3-8B
- **Samples**: 5,000
- **Epochs**: 5
- **Batch Size**: 1 (with 16 gradient accumulation)
- **Tensor Parallel**: 8
- **Learning Rate**: 3e-5
- **Max Steps**: 250

### GRPO-Specific Parameters

- **num_generations**: 4 (generations per prompt for group-relative comparison)
- **steps_per_generation**: 8 (training steps before regenerating)
- **max_prompt_length**: 1024
- **max_completion_length**: 512
- **LoRA**: r=64, alpha=128

## 🎯 How It Works

### Reward Function

The reward function evaluates generated completions by:

1. Extracting the answer after `####` marker from the generated text
2. Extracting the ground truth answer from the dataset
3. Comparing numeric values for exact match
4. Returning 1.0 for correct answers, 0.0 otherwise

```python
def extract_answer(completion: str) -> Optional[str]:
    """Extract final answer from GSM8K completion after #### marker."""
    match = re.search(r"####\s*([^\n]+)", completion)
    if match:
        answer = match.group(1).strip()
        num_match = re.search(r"[\d,]+(?:\.\d+)?", answer)
        if num_match:
            return num_match.group(0).replace(",", "")
    return None
```

### Dataset Format

Each training example contains:
```python
{
    "prompt": "Question text...",
    "answer": "Step-by-step reasoning...\n#### 42"
}
```

### GRPO Training

1. **Generation**: Model generates 4 completions per prompt
2. **Reward**: Each completion scored (0 or 1)
3. **Group Comparison**: Advantages computed relative to group average
4. **Policy Update**: Model learns to generate higher-reward responses

## 📊 Monitoring

Metrics are logged **per training step** to JSONL files in the output directory:
- `grpo_metrics_YYYYMMDD_HHMMSS.jsonl`

Each entry contains:
- `grpo_loss`: Training loss
- `reward_mean`: Average reward
- `reward_std`: Reward standard deviation  
- `grad_norm`: Gradient norm
- `learning_rate`: Current learning rate
- `tokens_generated`: Number of tokens generated
- `time_per_step_s`: Time per training step

## 🐛 Troubleshooting

### Compilation Issues
- Set `NEURON_EXTRACT_GRAPHS_ONLY=1` for first run
- Check Neuron SDK version compatibility

### Memory Issues
- Reduce `max_samples` in shell scripts
- Increase `GRADIENT_ACCUMULATION_STEPS`
- Reduce `num_generations`

### Reward Mismatches
- Verify answer extraction regex patterns
- Check dataset formatting matches expected structure
- Enable debug logging to inspect generated vs ground truth

## 📝 Customization

### Adjust Dataset Size

Edit shell scripts:
```bash
MAX_SAMPLES=2000  # Increase/decrease as needed
```

### Modify GRPO Parameters

Edit `grpo_qwen3_gsm8k.py`:
```python
grpo_config = NeuronGRPOConfig(
    max_prompt_length=2048,    # Increase for longer prompts
    max_completion_length=1024, # Increase for longer completions
    num_generations=8,         # More generations for better statistics
    steps_per_generation=16,   # Longer training between regenerations
    ...
)
```

### Change Reward Function

Modify the reward function in `create_reward_function()`:
```python
def reward_function(prompts, completions):
    rewards = []
    for prompt, completion in zip(prompts, completions):
        # Custom reward logic here
        reward = compute_custom_reward(prompt, completion)
        rewards.append(reward)
    return rewards
```

## 🔗 References

- [GSM8K Dataset](https://huggingface.co/datasets/openai/gsm8k)
- [Qwen3 Models](https://huggingface.co/Qwen)
- [GRPO Paper](https://arxiv.org/abs/2406.07827)
- [Neuron Training Guide](https://awsdocs-neuron.readthedocs-hosted.com/)

## 📄 License

Apache 2.0 License

