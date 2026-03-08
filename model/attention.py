import flax.nnx as nnx


class MultiHeadSelfAttention(nnx.Module):

    def __init__(self, embed_dim, num_heads, *, rngs):

        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            out_features=embed_dim,
            decode=False,
            rngs=rngs
        )

    def __call__(self, x, mask=None):

        attn_output = self.attention(x, mask=mask)

        return attn_output