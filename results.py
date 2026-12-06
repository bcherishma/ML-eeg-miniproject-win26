import csv
from pathlib import Path

COLUMNS = ["model", "subject", "seed", "fold", "y_true", "y_pred"]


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