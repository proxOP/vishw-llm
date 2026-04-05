import jax
import flax
import optax
import tiktoken

print("JAX devices:", jax.devices())
print("Flax version:", flax.__version__)
print("Tokenizer vocab size:", tiktoken.get_encoding("gpt2").n_vocab)



#Random test for github
print("Random test message")