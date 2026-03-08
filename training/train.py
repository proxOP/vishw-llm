import jax
import jax.numpy as jnp
import flax.nnx as nnx
import optax

from utils.dataset import create_gpt_batch


def loss_fn(model, batch):

    inputs, targets = batch

    logits = model(inputs)

    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits,
        targets
    ).mean()

    return loss


def create_optimizer(model):

    optimizer = nnx.Optimizer(
        model,
        optax.adamw(
            learning_rate=3e-4,
            weight_decay=0.01
        ),
        wrt=nnx.Param,
    )

    return optimizer


@nnx.jit
def train_step(model, optimizer, batch):

    grad_fn = nnx.value_and_grad(loss_fn)

    loss, grads = grad_fn(model, batch)

    optimizer.update(model, grads)

    return loss