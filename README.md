# llama3-gpt

A Llama-3-style causal language model built from scratch in PyTorch, designed for training on consumer GPUs (≥ 8 GB VRAM). Implements the modern transformer stack — RoPE, RMSNorm, SwiGLU, Flash Attention — as a clean, modular Python package with MLflow experiment tracking.

---

## Architecture

This model replaces every component of the classic GPT transformer with its Llama-3 equivalent:

| Component | Classic GPT | This Project | Why |
|---|---|---|---|
| Positional encoding | Learned absolute embeddings | **RoPE** | Encodes relative distance explicitly; enables context-length extrapolation |
| Normalisation | LayerNorm | **RMSNorm** | Drops mean-centering (empirically redundant); ~40% fewer norm FLOPs |
| FFN activation | ReLU / GeLU | **SwiGLU** | Learned multiplicative gate; outperforms GeLU at scale |
| Attention kernel | Scaled dot-product (O(T²)) | **Flash Attention** | O(T) memory; 2–4× faster; never materialises the T×T matrix |
| Tokenisation | Character-level | **BPE (tiktoken / HuggingFace)** | ~4× shorter sequences; morpheme-level semantics |

---

## Project Structure

```
LLM/
├── train.py                  # Entry point — run this
└── llama3_gpt/
    ├── __init__.py           # Public API surface
    ├── config.py             # ModelConfig + TrainingConfig dataclasses
    ├── model.py              # RMSNorm, RoPE, SwiGLU, CausalSelfAttention, Llama3GPT
    ├── tokenizer.py          # Tiktoken & HuggingFace BPE wrappers
    ├── data.py               # Streaming dataset + DataLoader factory
    ├── trainer.py            # Training loop, MLflow logging, checkpointing
    └── tests/
        ├── test_model.py     # Shape, gradient, and numerical unit tests
        └── test_tokenizer.py # Encode/decode roundtrip tests
```

---

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0 (Flash Attention requires `F.scaled_dot_product_attention`)
- CUDA-capable GPU (≥ 8 GB VRAM recommended; defaults tuned for 8 GB)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install tiktoken datasets transformers mlflow numpy
```

---

## Quick Start

```bash
# Clone / set up the project
cd ~/PycharmProjects/LLM

# Default run (TinyStories, GPT-2 tokenizer, bfloat16)
python train.py

# Override hyperparameters from the CLI
python train.py --max_steps 5000 --batch_size 4 --context_length 128

# Resume from a checkpoint
python train.py --resume checkpoints/checkpoint_005000.pt

# View experiment runs in MLflow
mlflow ui --backend-store-uri mlruns
# then open http://localhost:5000
```

---

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--run_name` | `llama3-gpt-v1` | MLflow run label |
| `--max_steps` | `10000` | Total gradient update steps |
| `--batch_size` | `8` | Sequences per micro-step |
| `--grad_accum` | `16` | Accumulation steps (effective batch = 8 × 16 = 128) |
| `--learning_rate` | `3e-4` | Peak AdamW learning rate |
| `--dtype` | `bfloat16` | `bfloat16` or `float32` |
| `--d_model` | `384` | Embedding dimension |
| `--n_layers` | `6` | Number of transformer blocks |
| `--n_heads` | `6` | Number of attention heads |
| `--context_length` | `256` | Token context window |
| `--resume` | — | Path to `.pt` checkpoint to resume from |

---

## Default Configuration

### Model (`ModelConfig`)

| Parameter | Value | Notes |
|---|---|---|
| `vocab_size` | 50257 | Set at runtime from tokenizer |
| `context_length` | 256 | Tokens per training window |
| `d_model` | 384 | Hidden dimension |
| `n_heads` | 6 | Attention heads (head_dim = 64) |
| `n_layers` | 6 | Transformer blocks |
| `ffn_multiplier` | 8/3 | SwiGLU hidden ≈ 1024 (memory-aligned) |
| `rope_theta` | 500 000 | Llama-3 extended RoPE base |
| `dropout` | 0.0 | Recommended for large datasets |

### Training (`TrainingConfig`)

| Parameter | Value | Notes |
|---|---|---|
| `dataset` | `roneneldan/TinyStories` | Streamed — no full download needed |
| `tokenizer` | `gpt2` (tiktoken) | 50 257 token BPE vocabulary |
| `batch_size` | 8 | Per micro-step (fits ≤ 8 GB VRAM) |
| `grad_accum_steps` | 16 | Effective batch = 128 |
| `learning_rate` | 3e-4 | Peak LR with cosine decay |
| `warmup_steps` | 500 | Linear LR warm-up |
| `weight_decay` | 0.1 | AdamW L2 regularisation |
| `grad_clip` | 1.0 | Gradient norm clipping |
| `dtype` | bfloat16 | No loss scaling needed |
| `use_gradient_checkpointing` | `True` | ~60% less activation VRAM |
| `compile_model` | `False` | Enable on GPUs with > 10 GB VRAM |

---

## VRAM Budget (8 GB GPU, default config)

| Component | VRAM |
|---|---|
| Model weights (bfloat16) | ~0.25 GB |
| Activations (Flash Attn + grad checkpoint) | ~0.60 GB |
| Gradients | ~0.25 GB |
| AdamW state (fp32 momentum) | ~0.50 GB |
| CUDA kernels + fragmentation headroom | ~0.50 GB |
| **Total** | **~2.1 GB** |

### If you hit `torch.OutOfMemoryError`

Work through these levers in order:

```bash
# 1. Reduce batch size first (linear impact)
python train.py --batch_size 4 --grad_accum 32

# 2. Shorten the context window (quadratic in naive attn, linear with Flash)
python train.py --context_length 128

# 3. Shrink the model
python train.py --d_model 256 --n_layers 4

# 4. Switch to float32 if bfloat16 is causing kernel OOM (rare)
python train.py --dtype float32

# 5. Set allocator env var before launching (reduces fragmentation)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py
```

---

## Experiment Tracking

Every run logs to MLflow automatically:

```
mlruns/
└── llama3-gpt/
    └── <run-id>/
        ├── params/        # All model + training hyperparameters
        ├── metrics/       # train/loss, val/loss, train/perplexity, train/lr
        └── tags/          # model_params count
```

```bash
mlflow ui --backend-store-uri mlruns
```

---

## Running Tests

```bash
# From the project root
python -m pytest llama3_gpt/tests/ -v

# Or with unittest directly
python -m unittest discover llama3_gpt/tests -v
```

The test suite covers:

- **RMSNorm** — output shape, unit RMS after normalisation, no bias parameter
- **RoPE** — cache shape, norm-preservation (rotation is an isometry)
- **SwiGLUFFN** — output shape, exactly three linear projections, no bias
- **CausalSelfAttention** — output shape, causal mask correctness
- **Llama3GPT** — logit shape, loss is finite and positive, weight tying, gradient flow, generation length, context-length assertion

---

## Scaling to Larger GPUs

| VRAM | Suggested config |
|---|---|
| 8 GB | Defaults (`d_model=384`, `batch=8`, `ctx=256`) |
| 16 GB | `--d_model 512 --batch_size 16 --context_length 512` |
| 24 GB | `--d_model 768 --n_layers 12 --batch_size 32 --context_length 1024 --compile_model` |
| 40 GB+ | `--d_model 1024 --n_layers 16 --batch_size 64 --context_length 2048 --compile_model` |

To switch datasets, pass any HuggingFace streaming dataset that has a `text` field:

```python
# In config.py or via a custom train.py
config.training.dataset_name = "HuggingFaceFW/fineweb-edu"
config.training.dataset_split = "train"
```

---

## Design Principles

- **Single responsibility** — each module owns exactly one concern (model, data, training, config).
- **Open/Closed** — adding a new tokenizer backend requires only a new subclass of `BaseTokenizer`; nothing else changes.
- **No magic numbers** — every hyperparameter lives in `config.py` and is logged to MLflow.
- **Fail loudly** — assertions on sequence length, head divisibility, and checkpoint existence surface errors immediately rather than silently producing wrong results.
- **PEP 8 + docstrings** — every public class and function documents its purpose, arguments, and the *reason* for its design.