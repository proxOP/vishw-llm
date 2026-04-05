from dataclasses import asdict, dataclass


@dataclass
class GPTConfig:
    vocab_size: int
    max_len: int = 160
    embed_dim: int = 192
    num_heads: int = 6
    ff_dim: int = 768
    num_layers: int = 6
    dropout_rate: float = 0.1

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)
