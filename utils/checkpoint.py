import json
from pathlib import Path

import flax.nnx as nnx
from flax import serialization

from model.config import GPTConfig
from model.gpt import MiniGPT


MODEL_STATE_FILE = "model.msgpack"
CONFIG_FILE = "config.json"


def save_checkpoint(model, checkpoint_dir, metadata=None):
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    param_state = nnx.state(model, nnx.Param)
    pure_state = nnx.to_pure_dict(param_state)

    config_payload = {
        "model": model.config.to_dict(),
        "metadata": metadata or {},
    }

    (checkpoint_path / CONFIG_FILE).write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )
    (checkpoint_path / MODEL_STATE_FILE).write_bytes(
        serialization.to_bytes(pure_state)
    )


def load_checkpoint(checkpoint_dir):
    checkpoint_path = Path(checkpoint_dir)

    config_payload = json.loads(
        (checkpoint_path / CONFIG_FILE).read_text(encoding="utf-8")
    )
    config = GPTConfig.from_dict(config_payload["model"])

    model = MiniGPT(config=config, rngs=nnx.Rngs(0))
    param_state = nnx.state(model, nnx.Param)
    pure_state = nnx.to_pure_dict(param_state)
    restored_pure_state = serialization.from_bytes(
        pure_state,
        (checkpoint_path / MODEL_STATE_FILE).read_bytes(),
    )
    nnx.replace_by_pure_dict(param_state, restored_pure_state)
    nnx.update(model, param_state)

    metadata = config_payload.get("metadata", {})

    return model, config, metadata
