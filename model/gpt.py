import flax.nnx as nnx
import jax.numpy as jnp

from model.embeddings import TokenAndPositionEmbedding
from model.transformer import TransformerBlock


class MiniGPT(nnx.Module):

    def __init__(
        self,
        vocab_size,
        max_len,
        embed_dim,
        num_heads,
        ff_dim,
        num_layers,
        *,
        rngs
    ):

        self.embedding = TokenAndPositionEmbedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            max_len=max_len,
            rngs=rngs
        )

        self.blocks = nnx.List([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                rngs=rngs
            )
            for _ in range(num_layers)
        ])

        self.output_layer = nnx.Linear(
            embed_dim,
            vocab_size,
            rngs=rngs
        )

    def __call__(self, tokens):

        x = self.embedding(tokens)

        for block in self.blocks:
            x = block(x)

        logits = self.output_layer(x)

        return logits