# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

LLaMA Factory is a unified framework for efficient fine-tuning of 100+ large language models. It supports various training approaches including full-tuning, freeze-tuning, LoRA, QLoRA, and advanced methods like DPO, PPO, ORPO, and KTO.

## Key Commands

### Installation
```bash
pip install -e ".[torch,metrics]" --no-build-isolation
```

Extra dependencies: `torch`, `torch-npu`, `metrics`, `deepspeed`, `liger-kernel`, `bitsandbytes`, `hqq`, `eetq`, `gptq`, `aqlm`, `vllm`, `sglang`, `galore`, `apollo`, `badam`, `adam-mini`, `qwen`, `minicpm_v`, `openmind`, `swanlab`, `dev`

### Training
```bash
# Basic training
llamafactory-cli train examples/train_lora/llama3_lora_sft.yaml

# With arguments override
llamafactory-cli train examples/train_lora/llama3_lora_sft.yaml learning_rate=1e-5 logging_steps=1

# Distributed training (uses torchrun automatically with multiple GPUs)
CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train examples/train_lora/llama3_lora_sft.yaml
```

### Inference
```bash
# CLI chat interface
llamafactory-cli chat examples/inference/llama3_lora_sft.yaml

# OpenAI-style API with vLLM
API_PORT=8000 llamafactory-cli api examples/inference/llama3.yaml infer_backend=vllm
```

### Model Export
```bash
# Merge LoRA adapters
llamafactory-cli export examples/merge_lora/llama3_lora_sft.yaml
```

### Evaluation
```bash
llamafactory-cli eval examples/train_lora/llama3_lora_eval.yaml
```

### Web UI
```bash
llamafactory-cli webui
```

### Testing and Code Quality
```bash
# Run pre-commit hooks
make commit

# Fix code style
make style

# Check code quality
make quality

# Run tests
make test
```

## Architecture

### Core Module Structure

- **`src/llamafactory/`**: Main package
  - **`cli.py`**: Command-line interface entry point with commands: `train`, `chat`, `api`, `eval`, `export`, `webui`, `webchat`
  - **`train/`**: Training implementations organized by method (`sft`, `dpo`, `ppo`, `kto`, `rm`, `pt`)
  - **`model/`**: Model loading, patching, and adapter management
  - **`data/`**: Dataset loading, preprocessing, and formatting (supports alpaca and sharegpt formats)
  - **`hparams/`**: Hyperparameter definitions and configuration management
  - **`api/`**: OpenAI-compatible API server
  - **`chat/`**: Interactive chat interface
  - **`eval/`**: Model evaluation on benchmarks (MMLU, C-Eval, CMMLU)
  - **`webui/`**: Gradio-based web interface (LLaMA Board)
  - **`extras/`**: Logging, callbacks, utilities, and environment management
  - **`third_party/`**: Third-party integrations (e.g., Muon optimizer)

### Configuration System

Training is configured via YAML files that specify:
- `model_name_or_path`: Model identifier (HuggingFace, ModelScope, or local path)
- `stage`: Training stage (`pt`, `sft`, `rm`, `ppo`, `dpo`, `kto`)
- `finetuning_type`: Method (`lora`, `qlora`, `full`, `freeze`, `oft`)
- `dataset`: Dataset name(s) from `data/dataset_info.json`
- `template`: Chat template name
- Training hyperparameters (learning rate, batch size, epochs, etc.)

### Dataset Management

Datasets are registered in `data/dataset_info.json` with metadata:
- `hf_hub_url`, `ms_hub_url`, or `file_name` for data location
- `formatting`: `alpaca` or `sharegpt`
- `columns`: Mapping of dataset columns to required fields
- `ranking`: Boolean for preference datasets

### Training Pipeline

1. **Configuration Loading**: Parse YAML config and command-line arguments
2. **Model Loading**: Load base model with optional quantization and adapter initialization
3. **Dataset Preparation**: Load and preprocess datasets according to format and template
4. **Trainer Setup**: Initialize trainer with appropriate callbacks and optimizers
5. **Training Execution**: Run training with distributed support via torchrun when multiple GPUs detected
6. **Checkpoint Saving**: Save adapters/full model and training state

### Device Support

- **CUDA GPUs**: Primary device support
- **Ascend NPU**: Use `ASCEND_RT_VISIBLE_DEVICES` instead of `CUDA_VISIBLE_DEVICES`
- **AMD ROCm**: Supported via Docker images

### Distributed Training

Multi-GPU training automatically uses torchrun when:
- Multiple devices detected via `get_device_count() > 1`
- Not using Ray distributed backend
- Or when `FORCE_TORCHRUN=1` environment variable is set

## Development Workflow

### Code Style

- Follows [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- Uses `ruff` for linting and formatting (see `pyproject.toml` for configuration)
- Pre-commit hooks enforce style consistency

### Adding New Models

1. Add model configuration to `src/llamafactory/extras/constants.py`
2. Add chat template to `src/llamafactory/data/template.py`
3. Implement model-specific patches in `src/llamafactory/model/` if needed

### Adding New Datasets

1. Add dataset entry to `data/dataset_info.json`
2. Ensure dataset follows alpaca or sharegpt format
3. Specify column mappings for custom column names

### Testing

Tests are located in `tests/` directory. Run with:
```bash
CUDA_VISIBLE_DEVICES= WANDB_DISABLED=true pytest -vv tests/
```

### Pull Request Process

1. Fork and clone repository
2. Create feature branch: `git checkout -b dev_your_branch`
3. Install dev dependencies: `pip install -e ".[dev]"`
4. Make changes and run quality checks:
   ```bash
   make commit
   make style && make quality
   make test
   ```
5. Submit PR from feature branch to `main`

## Environment Variables

- `CUDA_VISIBLE_DEVICES` / `ASCEND_RT_VISIBLE_DEVICES`: Select compute devices
- `USE_MODELSCOPE_HUB=1`: Use ModelScope instead of HuggingFace
- `USE_OPENMIND_HUB=1`: Use Modelers Hub
- `WANDB_API_KEY`: W&B logging authentication
- `SWANLAB_API_KEY`: SwanLab logging authentication
- `FORCE_TORCHRUN=1`: Force distributed training mode
- `DISABLE_VERSION_CHECK=1`: Skip version compatibility checks