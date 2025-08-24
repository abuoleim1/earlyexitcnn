# Energy-Aware Early-Exit CNN
An image classifier that stops early on easy images which saves computions and energy while keeping accuracy high.

## Why this matters
On-device and large-scale inference is expensive. Early-exit models reduce average latency and energy by exiting at intermediate heads when confidence is high.

## What’s here
- `EarlyExitCNN` with an intermediate exit head
- Baseline training and joint-training of heads
- Confidence-based early-exit inference with threshold τ
- Simple benchmarking for accuracy, early-exit rate, and wall-clock latency

## My results with Base Accuracy 0.85 and Wall Times 7.8s
  Early-exit CNN: 1.37× faster at ~1.7 pt accuracy drop (less than 2%!) (τ=0.60); conservative setting (maybe medical applications? since accuracy should be the highest) 1.26× at ~0.6 pt drop (τ=0.70).

## Quickstart
```bash
# 1) create venv (optional)
python -m venv .venv && source .venv/bin/activate

# 2) install deps
pip install -r requirements.txt

# 3) train baseline (final head only)
python -m src.train --epochs 5

# 4) joint-train both heads
python -m src.train --epochs 10 --joint

# 5) run early-exit inference with a threshold
python -m src.infer --threshold 0.90
```

## My results with base accuracy 0.85 and wall times 7.8s
  Early-exit CNN: 1.37× faster at ~1.7 pt accuracy drop (τ=0.60); conservative setting 1.26× at ~0.6 pt drop (τ=0.70).

## Table
| τ    | Early-Exit Rate  | Acc    | Wall Time (s) |
|------|------------------|-------|---------------|
| 0.50 | 65.78%           | 0.81  | 5.11          |
| 0.60 | 51.94%           | 0.83  | 5.60          |
| 0.70 | 39.58%           | 0.845 | 6.13          |

## Project layout
```
earlyexit-cnn/
  README.md
  requirements.txt
  pyproject.toml
  Makefile
  Dockerfile
  data/
  notebooks/
    00_baseline.ipynb
    10_tradeoffs.ipynb
  src/
    __init__.py
    models.py
    train.py
    infer.py
    metrics.py
    utils.py
```

## Limitations & Next steps
- Confidence may be miscalibrated → try temperature scaling.
- FLOPs proxy is approximate → integrate a FLOPs counter (fvcore/ptflops) later.
- Add more exit heads, int8 quantization for “easy” inputs, and ONNX export.

## Project: Energy-Aware Early-Exit CNN (PyTorch, CIFAR-10)

Built a multi-exit CNN with confidence-gated, conditional execution; achieved 1.37× model-time speedup at ~1.7-pt accuracy drop (τ=0.60) and 1.26× at ~0.6-pt drop (τ=0.70) vs no-EE baseline.

Implemented joint training with weighted multi-exit loss (α=0.4) and a heavy-tail architecture (conv-only blocks after the early exit) to increase skip-able compute; reached ~52% early exits at τ=0.60.

Wrote a threshold-sweep benchmark (CSV + plots) and switched to model-only timing with device sync to isolate compute; automated selection of the best τ.

Added conditional inference path (compute deep layers only for hard samples), checkpointing, CLI flags, and clean notebooks/figures for reproducibility.

Training recipe: label smoothing, cosine LR, light augmentation; accelerated on Apple MPS.