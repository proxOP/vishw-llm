import jax.numpy as jnp
import flax.nnx as nnx


class TokenAndPositionEmbedding(nnx.Module):

    def __init__(self, vocab_size, embed_dim, max_len, *, rngs):
        self.token_emb = nnx.Embed(
            num_embeddings=vocab_size,
            features=embed_dim,
            rngs=rngs
        )

        self.pos_emb = nnx.Embed(
            num_embeddings=max_len,
            features=embed_dim,
            rngs=rngs
        )

    def __call__(self, tokens):

        seq_len = tokens.shape[1]

        positions = jnp.arange(seq_len)[None, :]

        token_embeddings = self.token_emb(tokens)
        position_embeddings = self.pos_emb(positions)

        return token_embeddings + position_embeddings