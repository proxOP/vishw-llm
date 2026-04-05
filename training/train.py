import flax.nnx as nnx
import optax


def loss_fn(model, batch, deterministic):

    inputs, targets = batch
    logits = model(inputs, deterministic=deterministic)

    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits,
        targets
    ).mean()

    return loss


def create_learning_rate_schedule(steps, warmup_steps, peak_learning_rate, end_learning_rate):
    if steps <= 1:
        return optax.constant_schedule(peak_learning_rate)

    warmup_steps = min(warmup_steps, steps - 1)

    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=peak_learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=steps,
        end_value=end_learning_rate,
    )


def create_optimizer(model, learning_rate_schedule):

    optimizer = nnx.Optimizer(
        model,
        optax.adamw(
            learning_rate=learning_rate_schedule,
            weight_decay=0.01
        ),
        wrt=nnx.Param,
    )

    return optimizer


@nnx.jit
def train_step(model, optimizer, batch):

    grad_fn = nnx.value_and_grad(
        lambda current_model, current_batch: loss_fn(
            current_model,
            current_batch,
            deterministic=False,
        )
    )

    loss, grads = grad_fn(model, batch)
    optimizer.update(model, grads)

    return loss


@nnx.jit
def eval_step(model, batch):
    return loss_fn(model, batch, deterministic=True)
