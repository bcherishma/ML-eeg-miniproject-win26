import csv
from pathlib import Path

COLUMNS = ["model", "subject", "seed", "fold", "y_true", "y_pred"]
HISTORY_COLUMNS = ["model", "subject", "seed", "fold", "epoch",
                   "train_loss", "val_loss", "train_acc", "val_acc"]


def save_predictions(model, subject, seed, fold, y_true, y_pred):
    path = Path("results") / f"predictions_{model}.csv"
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(COLUMNS)
        for t, p in zip(y_true, y_pred):
            writer.writerow([model, subject, seed, fold, int(t), int(p)])


def save_history(model, subject, seed, fold, history):
    """history: dict with lists train_loss, val_loss, train_acc, val_acc (one value per epoch)."""
    path = Path("results") / f"history_{model}.csv"
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(HISTORY_COLUMNS)
        for epoch in range(len(history["train_loss"])):
            writer.writerow([model, subject, seed, fold, epoch,
                             history["train_loss"][epoch], history["val_loss"][epoch],
                             history["train_acc"][epoch], history["val_acc"][epoch]])