# Epoch loop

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
    ap.JsonLogger(save_dir="logs/"),
)

for epoch in range(128):
    # Summary is averages of logged scalars in step functions.
    train_state, summary = train_epoch(train_state, train_loader)
    summary |= eval_epoch(train_state, val_loader)
    assert summary == {"train/loss": 0, "train/acc1": 1.0, "val/loss": 0.5, "val/acc1": 0.75}

    logger.log_summary(summary, epoch=epoch)
```