import flax.nnx as nnx
import jax.numpy as jnp

from model.config import GPTConfig
from model.embeddings import TokenAndPositionEmbedding
from model.transformer import TransformerBlock


class MiniGPT(nnx.Module):

    def __init__(
        self,
        config=None,
        vocab_size=None,
        max_len=None,
        embed_dim=None,
        num_heads=None,
        ff_dim=None,
        num_layers=None,
        *,
        rngs
    ):
        if config is None:
            config = GPTConfig(
                vocab_size=vocab_size,
                max_len=max_len,
                embed_dim=embed_dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                num_layers=num_layers,
            )

        self.config = config
        self.max_len = config.max_len

        self.embedding = TokenAndPositionEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.embed_dim,
            max_len=config.max_len,
            rngs=rngs
        )

        self.blocks = nnx.List([
            TransformerBlock(
                embed_dim=config.embed_dim,
                num_heads=config.num_heads,
                ff_dim=config.ff_dim,
                dropout_rate=config.dropout_rate,
                rngs=rngs
            )
            for _ in range(config.num_layers)
        ])

        self.output_layer = nnx.Linear(
            config.embed_dim,
            config.vocab_size,
            rngs=rngs
        )

    def __call__(self, tokens, mask=None, deterministic=True):

        x = self.embedding(tokens)

        if mask is None:
            seq_len = tokens.shape[1]
            mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=bool))

        for block in self.blocks:
            x = block(x, mask=mask, deterministic=deterministic)

        logits = self.output_layer(x)

        return logits
