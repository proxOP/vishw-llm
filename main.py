import jax.numpy as jnp
import flax.nnx as nnx
import numpy as np

from utils.tokenizer import GPT2Tokenizer
from utils.dataset import StoryDataset, create_gpt_batch
from model.gpt import MiniGPT
from training.train import create_optimizer, train_step

from pathlib import Path


# load dataset
file_path = Path("data/tinystories.txt")

with open(file_path, "r", encoding="utf-8") as f:
    data = f.read()

stories = data.split("<|endoftext|>")

# limit stories for local CPU training
stories = stories[:2000]


tokenizer = GPT2Tokenizer()

dataset = StoryDataset(stories, tokenizer, max_len=128)


# build model
model = MiniGPT(
    vocab_size=tokenizer.vocab_size,
    max_len=128,
    embed_dim=64,
    num_heads=4,
    ff_dim=256,
    num_layers=2,
    rngs=nnx.Rngs(0)
)

optimizer = create_optimizer(model)


batch_size = 16
steps = 1000


for step in range(steps):

    # sample random batch
    indices = np.random.randint(0, len(dataset), batch_size)

    batch_tokens = np.stack([dataset[i] for i in indices])

    inputs, targets = create_gpt_batch(batch_tokens)

    inputs = jnp.array(inputs)
    targets = jnp.array(targets)

    loss = train_step(model, optimizer, (inputs, targets))

    if step % 5 == 0:
        print(f"Step {step} | Loss: {float(loss):.4f}")


    from inference.generate import generate_text


print("\nGenerating text...\n")

text = generate_text(
    model,
    tokenizer,
    prompt="Once upon a time",
    max_new_tokens=40
)

print(text)     