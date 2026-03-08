# Vishw-LLM

Vishw is a minimal GPT-style Large Language Model implemented from scratch using **JAX + Flax NNX**.

This project demonstrates how modern LLMs work internally by implementing:

- Tokenization (GPT-2 BPE)
- Transformer architecture
- Multi-head self-attention
- GPT training pipeline
- Autoregressive text generation

## Architecture
tokens
↓
Token + Position Embedding
↓
Transformer Blocks
↓
Linear Output Layer
↓
Vocabulary Logits


## Features

- JAX-based transformer implementation
- Training pipeline using TinyStories dataset
- Autoregressive text generation
- Minimal and educational implementation

## Example
Prompt:
Once upon a time

Output:
Once upon a time there was a little girl who loved to explore the forest...