import jax.numpy as jnp


def generate_text(model, tokenizer, prompt, max_new_tokens=50):

    tokens = tokenizer.encode(prompt)

    for _ in range(max_new_tokens):

        input_tokens = jnp.array(tokens[-127:])[None, :]

        logits = model(input_tokens)

        next_token_logits = logits[0, -1]

        next_token = int(jnp.argmax(next_token_logits))

        tokens.append(next_token)

    return tokenizer.decode(tokens)