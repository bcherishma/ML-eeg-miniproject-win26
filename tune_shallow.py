import csv
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from run_shallow import build_shallow, CONFIG, TRAIN
import run_shallow
from train import run_subject

# Small grid. Everything else stays at the defaults in run_shallow.py.
GRID = dict(
    lr=[1e-4, 3e-4],
    n_filters=[10, 20, 40],
    dropout=[0.5],
)
# Longer schedule than EEGNet: this model learns more slowly (see report).
SCHEDULE = dict(max_epochs=400, patience=100, batch_size=16)

SUBJECTS = [1, 2]     # tuning uses a few subjects and one seed to keep it cheap
SEEDS = (0,)
OUT = Path("results") / "tuning_shallow.csv"


def val_summary(model_name):
    """Mean validation accuracy and loss at each fold's best (lowest val loss) epoch.
    The configuration is chosen on these validation numbers, never on test accuracy."""
    h = pd.read_csv(Path("results") / f"history_{model_name}.csv")
    best = h.loc[h.groupby(["subject", "seed", "fold"])["val_loss"].idxmin()]
    return best["val_acc"].mean(), best["val_loss"].mean(), best["epoch"].mean()


def main():
    keys = list(GRID)
    rows = []
    for values in itertools.product(*GRID.values()):
        cfg = dict(zip(keys, values))
        name = "shallow_tune_" + "_".join(f"{k}{v}" for k, v in cfg.items())
        lr = cfg.pop("lr")

        # build_shallow reads run_shallow.CONFIG, so update it for this configuration
        run_shallow.CONFIG.clear()
        run_shallow.CONFIG.update(CONFIG_DEFAULT)
        run_shallow.CONFIG.update(cfg)

        test_accs = [run_subject(name, build_shallow, s, seeds=SEEDS, lr=lr, **SCHEDULE)
                     for s in SUBJECTS]
        val_acc, val_loss, best_epoch = val_summary(name)
        row = dict(lr=lr, **cfg, val_acc=round(float(val_acc), 4), val_loss=round(float(val_loss), 4),
                   mean_best_epoch=round(float(best_epoch), 1),
                   test_acc=round(float(np.mean(test_accs)), 4))
        rows.append(row)
        print(row)

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best = min(rows, key=lambda r: r["val_loss"])
    print("\nBest configuration (lowest validation loss):", best)


CONFIG_DEFAULT = dict(CONFIG)

if __name__ == "__main__":
    main()
