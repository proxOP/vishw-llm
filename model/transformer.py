import flax.nnx as nnx
import jax.numpy as jnp


class TransformerBlock(nnx.Module):

    def __init__(self, embed_dim, num_heads, ff_dim, *, rngs):

        # attention
        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            out_features=embed_dim,
            decode=False,
            rngs=rngs
        )

        # feed forward network
        self.ffn = nnx.Sequential(
            nnx.Linear(embed_dim, ff_dim, rngs=rngs),
            nnx.gelu,
            nnx.Linear(ff_dim, embed_dim, rngs=rngs)
        )

        # layer norms
        self.norm1 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.norm2 = nnx.LayerNorm(embed_dim, rngs=rngs)

    def __call__(self, x, mask=None):

        # attention block
        attn_out = self.attention(self.norm1(x), mask=mask)
        x = x + attn_out

        # feed forward block
        ffn_out = self.ffn(self.norm2(x))
        x = x + ffn_out

        return x