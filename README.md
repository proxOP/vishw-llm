# Vishw-LLM

Vishw-LLM is a compact GPT-style language model built with JAX and Flax NNX.

## Overview

- GPT-2 tokenization with `tiktoken`
- causal self-attention
- dropout regularization
- warmup and cosine learning-rate decay
- train and validation split
- checkpoint save and load
- standalone inference

## Structure

- `main.py`: training entrypoint
- `inference/generate.py`: inference from a saved checkpoint
- `model/gpt.py`: model definition
- `model/transformer.py`: transformer block
- `training/train.py`: optimizer and training utilities
- `utils/checkpoint.py`: checkpoint helpers

## Training

```bash
venv\Scripts\python.exe main.py --steps 1000 --batch-size 6 --max-stories 4000 --eval-every 100 --val-batches 8 --checkpoint-dir checkpoints\latest
```

Disable the progress bar:

```bash
venv\Scripts\python.exe main.py --steps 1000 --batch-size 6 --max-stories 4000 --eval-every 100 --val-batches 8 --checkpoint-dir checkpoints\latest --no-progress-bar
```

Common flags:

- `--data-path`
- `--max-stories`
- `--max-len`
- `--embed-dim`
- `--num-heads`
- `--ff-dim`
- `--num-layers`
- `--dropout-rate`
- `--batch-size`
- `--steps`
- `--warmup-steps`
- `--learning-rate`
- `--end-learning-rate`
- `--val-ratio`
- `--eval-every`
- `--val-batches`

## Inference

From the best checkpoint:

```bash
venv\Scripts\python.exe inference\generate.py --checkpoint-dir checkpoints\latest\best --prompt "Once upon a time" --max-new-tokens 80
```

From the final checkpoint:

```bash
venv\Scripts\python.exe inference\generate.py --checkpoint-dir checkpoints\latest --prompt "Once upon a time" --max-new-tokens 80
```

## Checkpoints

- `checkpoints\latest`: final checkpoint
- `checkpoints\latest\best`: best validation checkpoint

Each checkpoint directory contains:

- `config.json`
- `model.msgpack`

## Notes

- The current inference path uses greedy decoding.
- If memory is tight, reduce `--batch-size` first.
