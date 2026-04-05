import argparse
import sys
from pathlib import Path

import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.checkpoint import load_checkpoint


def generate_text(model, tokenizer, prompt, max_new_tokens=50, temperature=1.0):

    tokens = tokenizer.encode(prompt)
    max_context_tokens = model.max_len - 1

    for _ in range(max_new_tokens):

        input_tokens = jnp.array(tokens[-max_context_tokens:])[None, :]

        logits = model(input_tokens)

        next_token_logits = logits[0, -1] / max(temperature, 1e-5)
        next_token = int(jnp.argmax(next_token_logits))

        tokens.append(next_token)

    return tokenizer.decode(tokens)


def main():
    parser = argparse.ArgumentParser(description="Run inference from a saved checkpoint.")
    parser.add_argument("--checkpoint-dir", required=True, help="Directory containing a saved model checkpoint.")
    parser.add_argument("--prompt", default="Once upon a time", help="Prompt to continue.")
    parser.add_argument("--max-new-tokens", type=int, default=40, help="Number of tokens to generate.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Logit temperature before greedy selection.")
    args = parser.parse_args()

    model, _, metadata = load_checkpoint(args.checkpoint_dir)
    tokenizer_name = metadata.get("tokenizer")

    if tokenizer_name != "gpt2":
        raise ValueError(f"Unsupported tokenizer in checkpoint metadata: {tokenizer_name}")

    from utils.tokenizer import GPT2Tokenizer

    text = generate_text(
        model=model,
        tokenizer=GPT2Tokenizer(),
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    print(text)


if __name__ == "__main__":
    main()
