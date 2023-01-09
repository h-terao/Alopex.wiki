# Epoch and Logging

Epoch loop and logging are common training routines for deep learning experiments. Alopex provides transformation functions that transform step functions into epoch functions and simple loggers. These functions shorten epoch loop and logging implementation as follows:

```python
import alopex as ap

def train_step(train_state, batch):
    new_train_state = ...  # Update train_state.
    scalars = {"loss": 0, "acc1": 1.0}  # Dictionary of scalars.
    return new_train_state, scalars

def eval_step(train_state, batch):
    scalars = {"loss": 0.5, "acc1": 0.75}
    return scalars

train_epoch = ap.train_epoch(train_step, prefix="train/")
eval_epoch = ap.eval_epoch(eval_step, prefix="val/")

logger = ap.LoggerCollection(
    ap.ConsoleLogger(),
    ap.DiskLogger(save_dir="logs/"),
)

for epoch in range(max_epochs):
    # Summary is averages of logged scalars in step functions.
    train_state, summary = train_epoch(train_state, train_loader)
    summary |= eval_epoch(train_state, val_loader)
    assert summary == {"train/loss": 0, "train/acc1": 1.0, "val/loss": 0.5, "val/acc1": 0.75}

    logger.log_summary(summary, epoch=epoch)
```

# Statistic Transformation

Statistic transformation creates functions that compute statistics of the wrapped functions. For example, you can obtain FLOPs, MACs, and latency of functions.

```python
@jax.jit
def add(x, y):
    return x + y

FLOPs = ap.flop(add)(1, 1)  
GFLOPs = ap.flop(add, unit="G")(1, 1)  
MACs = ap.mac(add)(1, 1)
latency = ap.latency(add, num_iters=100, warmup_iters=100)(1, 1)  # seconds / forward pass.
memory_access = ap.memory_access(add)(1, 1)
```

# Harvest Transformation

Harvest transformation

```python
def fun(x, y):
    x = ap.sow(2 * x, tag="tracked", name="x")
    return x + y

assert fun(1, 2) == 4
assert ap.plant(fun, tag="tracked")({"x": 10})(1, 2) == 12
assert ap.reap(fun, tag="tracked")(1, 2) == {"x": 2}
```