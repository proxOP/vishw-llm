import argparse
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from inference.generate import generate_text
from model.config import GPTConfig
from model.gpt import MiniGPT
from training.train import (
    create_learning_rate_schedule,
    create_optimizer,
    eval_step,
    train_step,
)
from utils.checkpoint import save_checkpoint
from utils.dataset import StoryDataset, create_gpt_batch
from utils.tokenizer import GPT2Tokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Train the JAX MiniGPT model and save a checkpoint.")
    parser.add_argument("--data-path", default="data/tinystories.txt", help="Path to the training corpus.")
    parser.add_argument("--checkpoint-dir", default="checkpoints/latest", help="Directory to write the trained model.")
    parser.add_argument("--max-stories", type=int, default=4000, help="Maximum number of stories to load.")
    parser.add_argument("--max-len", type=int, default=160, help="Sequence length including the shifted target token.")
    parser.add_argument("--embed-dim", type=int, default=192, help="Embedding dimension.")
    parser.add_argument("--num-heads", type=int, default=6, help="Number of attention heads.")
    parser.add_argument("--ff-dim", type=int, default=768, help="Feed-forward hidden dimension.")
    parser.add_argument("--num-layers", type=int, default=6, help="Number of transformer blocks.")
    parser.add_argument("--dropout-rate", type=float, default=0.1, help="Dropout rate used during training.")
    parser.add_argument("--batch-size", type=int, default=6, help="Batch size. Lower this first if RAM gets tight.")
    parser.add_argument("--steps", type=int, default=1500, help="Number of optimizer steps.")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup steps for the learning-rate schedule.")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Peak learning rate.")
    parser.add_argument("--end-learning-rate", type=float, default=3e-5, help="Final learning rate after cosine decay.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Fraction of stories reserved for validation.")
    parser.add_argument("--eval-every", type=int, default=100, help="Run validation every N training steps.")
    parser.add_argument("--val-batches", type=int, default=8, help="Number of random validation batches per evaluation.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for model init and data split.")
    parser.add_argument("--log-every", type=int, default=25, help="Log training loss every N steps.")
    parser.add_argument("--sample-prompt", default="Once upon a time", help="Prompt used after training.")
    parser.add_argument("--sample-tokens", type=int, default=40, help="Number of sample tokens to generate after training.")
    parser.add_argument("--no-progress-bar", action="store_true", help="Disable the live training progress bar.")
    return parser.parse_args()


def load_stories(data_path, max_stories):
    with open(data_path, "r", encoding="utf-8") as f:
        data = f.read()

    stories = data.split("<|endoftext|>")
    stories = [story.strip() for story in stories if story.strip()]

    return stories[:max_stories]


def split_stories(stories, val_ratio, seed):
    if len(stories) < 2:
        return stories, stories

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(stories))
    val_size = max(1, int(len(stories) * val_ratio))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    if len(train_indices) == 0:
        train_indices = indices[val_size - 1:]
        val_indices = indices[:val_size - 1]

    train_stories = [stories[i] for i in train_indices]
    val_stories = [stories[i] for i in val_indices] if len(val_indices) > 0 else train_stories

    return train_stories, val_stories


def count_parameters(model):
    _, state = nnx.split(model)
    pure_state = nnx.to_pure_dict(state)
    leaves = jax.tree_util.tree_leaves(pure_state)
    return sum(int(np.prod(leaf.shape)) for leaf in leaves if hasattr(leaf, "shape"))


def format_mib(num_bytes):
    return f"{num_bytes / (1024 * 1024):.2f} MiB"


def sample_batch(dataset, batch_size):
    indices = np.random.randint(0, len(dataset), batch_size)
    batch_tokens = np.stack([dataset[i] for i in indices])
    inputs, targets = create_gpt_batch(batch_tokens)
    return jnp.array(inputs), jnp.array(targets)


def evaluate_model(model, dataset, batch_size, val_batches):
    losses = []

    for _ in range(val_batches):
        batch = sample_batch(dataset, batch_size)
        losses.append(float(eval_step(model, batch)))

    return sum(losses) / len(losses)


def main():
    args = parse_args()

    file_path = Path(args.data_path)
    stories = load_stories(file_path, args.max_stories)

    if not stories:
        raise ValueError(f"No stories were loaded from {file_path}.")

    tokenizer = GPT2Tokenizer()
    train_stories, val_stories = split_stories(stories, args.val_ratio, args.seed)
    train_dataset = StoryDataset(train_stories, tokenizer, max_len=args.max_len)
    val_dataset = StoryDataset(val_stories, tokenizer, max_len=args.max_len)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        max_len=args.max_len,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        ff_dim=args.ff_dim,
        num_layers=args.num_layers,
        dropout_rate=args.dropout_rate,
    )

    model = MiniGPT(config=config, rngs=nnx.Rngs(args.seed))
    learning_rate_schedule = create_learning_rate_schedule(
        steps=args.steps,
        warmup_steps=min(args.warmup_steps, args.steps),
        peak_learning_rate=args.learning_rate,
        end_learning_rate=args.end_learning_rate,
    )
    optimizer = create_optimizer(model, learning_rate_schedule)

    param_count = count_parameters(model)
    param_bytes = param_count * 4
    best_val_loss = float("inf")
    latest_val_loss = None
    best_checkpoint_dir = Path(args.checkpoint_dir) / "best"

    print(f"Config: {config}")
    print(f"Parameters: {param_count:,}")
    print(f"Approx. weight memory (fp32): {format_mib(param_bytes)}")
    print(f"Train stories: {len(train_stories)}")
    print(f"Validation stories: {len(val_stories)}")
    print(f"Batch size: {args.batch_size}")

    step_iter = range(args.steps)
    progress = None

    if not args.no_progress_bar:
        progress = tqdm(step_iter, total=args.steps, desc="Training", dynamic_ncols=True)
        step_iter = progress

    for step in step_iter:
        batch = sample_batch(train_dataset, args.batch_size)
        loss = train_step(model, optimizer, batch)
        train_loss = float(loss)
        current_lr = float(learning_rate_schedule(step))

        if progress is not None:
            postfix = {
                "loss": f"{train_loss:.4f}",
                "lr": f"{current_lr:.6f}",
            }
            if latest_val_loss is not None:
                postfix["val"] = f"{latest_val_loss:.4f}"
            progress.set_postfix(postfix)

        if step % args.log_every == 0 or step == args.steps - 1:
            message = f"Step {step} | Train Loss: {train_loss:.4f} | LR: {current_lr:.6f}"
            if progress is not None:
                progress.write(message)
            else:
                print(message)

        should_eval = (step % args.eval_every == 0) or (step == args.steps - 1)
        if should_eval and len(val_dataset) > 0:
            val_loss = evaluate_model(model, val_dataset, args.batch_size, args.val_batches)
            latest_val_loss = val_loss
            message = f"Step {step} | Val Loss: {val_loss:.4f}"
            if progress is not None:
                progress.write(message)
                progress.set_postfix({
                    "loss": f"{train_loss:.4f}",
                    "lr": f"{current_lr:.6f}",
                    "val": f"{latest_val_loss:.4f}",
                })
            else:
                print(message)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model,
                    best_checkpoint_dir,
                    metadata={
                        "tokenizer": "gpt2",
                        "training_data": str(file_path),
                        "steps": args.steps,
                        "best_step": step,
                        "best_val_loss": val_loss,
                        "train_stories": len(train_stories),
                        "val_stories": len(val_stories),
                        "parameter_count": param_count,
                    },
                )
                message = f"Saved improved checkpoint to: {best_checkpoint_dir.resolve()}"
                if progress is not None:
                    progress.write(message)
                else:
                    print(message)

    if progress is not None:
        progress.close()

    save_checkpoint(
        model,
        args.checkpoint_dir,
        metadata={
            "tokenizer": "gpt2",
            "training_data": str(file_path),
            "steps": args.steps,
            "best_val_loss": best_val_loss,
            "train_stories": len(train_stories),
            "val_stories": len(val_stories),
            "parameter_count": param_count,
        },
    )
    print(f"\nSaved final checkpoint to: {Path(args.checkpoint_dir).resolve()}\n")

    sample = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.sample_prompt,
        max_new_tokens=args.sample_tokens,
    )
    print(sample)


if __name__ == "__main__":
    main()
