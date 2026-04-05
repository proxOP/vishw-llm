import flax.nnx as nnx


class TransformerBlock(nnx.Module):

    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate, *, rngs):

        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            out_features=embed_dim,
            dropout_rate=dropout_rate,
            decode=False,
            rngs=rngs
        )

        self.ffn = nnx.Sequential(
            nnx.Linear(embed_dim, ff_dim, rngs=rngs),
            nnx.gelu,
            nnx.Linear(ff_dim, embed_dim, rngs=rngs)
        )

        self.attention_dropout = nnx.Dropout(rate=dropout_rate, rngs=rngs)
        self.ffn_dropout = nnx.Dropout(rate=dropout_rate, rngs=rngs)
        self.norm1 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.norm2 = nnx.LayerNorm(embed_dim, rngs=rngs)

    def __call__(self, x, mask=None, deterministic=True):

        attn_out = self.attention(
            self.norm1(x),
            mask=mask,
            deterministic=deterministic,
        )
        attn_out = self.attention_dropout(attn_out, deterministic=deterministic)
        x = x + attn_out

        ffn_out = self.ffn(self.norm2(x))
        ffn_out = self.ffn_dropout(ffn_out, deterministic=deterministic)
        x = x + ffn_out

        return x
