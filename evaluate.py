"""Tables, statistics and plots from results/predictions_<model>.csv and history_<model>.csv.

Usage (from the project root):
    python evaluate.py                          # all models found in results/
    python evaluate.py eegnet shallow           # only these models
    python evaluate.py --subject 3 --fold -1    # subject-curve plot: subject 3, mean of 5 folds
    (--subject 1 --seed 0 --fold 0 are the defaults: one single training run)

Outputs: results/plots/*.png and results/subject_accuracy.csv
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # save PNGs, no window needed
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

RESULTS = Path("results")
PLOTS = RESULTS / "plots"
CHANCE, ALPHA = 0.5, 0.05
CLASS_NAMES = ["fists", "feet"]
METRICS = ["train_loss", "val_loss", "train_acc", "val_acc"]


# ---------------------------------------------------------------- loading
def load_predictions(model):
    """-> {(subject, seed): (y_true list, y_pred list)}, pooled over the 5 folds."""
    data = defaultdict(lambda: ([], []))
    with open(RESULTS / f"predictions_{model}.csv") as f:
        for r in csv.DictReader(f):
            key = (int(r["subject"]), int(r["seed"]))
            data[key][0].append(int(r["y_true"]))
            data[key][1].append(int(r["y_pred"]))
    sizes = {len(v[0]) for v in data.values()}
    if len(sizes) > 1:
        print(f"WARNING [{model}]: (subject, seed) groups have different sizes {sizes}. "
              "Duplicate rows from a re-run? Delete the CSVs and run again.")
    return data


def load_history(model):
    """-> {(subject, seed, fold): {metric: [value per epoch]}}"""
    runs = defaultdict(lambda: defaultdict(list))
    with open(RESULTS / f"history_{model}.csv") as f:
        for r in csv.DictReader(f):
            key = (int(r["subject"]), int(r["seed"]), int(r["fold"]))
            for m in METRICS:
                runs[key][m].append(float(r[m]))
    return runs


# ------------------------------------------------------------- statistics
def subject_accuracies(data):
    """-> {subject: [accuracy per seed]}, n_trials per subject-seed."""
    acc, n = defaultdict(list), 0
    for (subj, _seed), (t, p) in sorted(data.items()):
        t, p = np.array(t), np.array(p)
        acc[subj].append(float((t == p).mean()))
        n = len(t)
    return acc, n


def significance_threshold(n):
    """Smallest accuracy that is above chance at ALPHA (one-sided binomial test)."""
    for k in range(n + 1):
        if stats.binomtest(k, n, CHANCE, alternative="greater").pvalue < ALPHA:
            return k / n
    return 1.0


def subject_pvalue(mean_acc, n):
    k = int(round(mean_acc * n))
    return stats.binomtest(k, n, CHANCE, alternative="greater").pvalue


def summarize(model, acc, n):
    """Print the per-subject table and group statistics. Returns subject means and p-values."""
    subjects = sorted(acc)
    means = {s: float(np.mean(acc[s])) for s in subjects}
    pvals = {s: subject_pvalue(means[s], n) for s in subjects}
    thr = significance_threshold(n)

    print(f"\n=== {model} ===  (n = {n} trials per subject; above chance needs >= {thr:.3f})")
    print("subject  mean_acc  std_seeds  p(binomial)  above_chance")
    for s in subjects:
        print(f"{s:7d}  {means[s]:8.3f}  {np.std(acc[s]):9.3f}  {pvals[s]:11.4f}  "
              f"{'yes' if pvals[s] < ALPHA else 'no'}")

    vals = np.array([means[s] for s in subjects])
    n_sig = sum(p < ALPHA for p in pvals.values())
    print(f"mean {vals.mean():.3f} | std {vals.std(ddof=1):.3f} | median {np.median(vals):.3f} "
          f"| above chance: {n_sig}/{len(subjects)} subjects")
    w = stats.wilcoxon(vals - CHANCE, alternative="greater")
    print(f"Wilcoxon across subjects vs 50%: p = {w.pvalue:.4f} (n = {len(vals)} subjects)")
    return means, pvals


# ------------------------------------------------------------------ plots
def plot_subject_bars(all_acc, ns):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    models = list(all_acc)
    subjects = sorted(set().union(*[set(a) for a in all_acc.values()]))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        xs = [subjects.index(s) + (i - (len(models) - 1) / 2) * width for s in all_acc[m]]
        means = [np.mean(all_acc[m][s]) for s in all_acc[m]]
        errs = [np.std(all_acc[m][s]) for s in all_acc[m]]
        ax.bar(xs, means, width, yerr=errs, capsize=3, label=m)
    ax.axhline(CHANCE, color="gray", ls="--", label="chance (50%)")
    thr = significance_threshold(max(ns.values()))
    ax.axhline(thr, color="red", ls=":", label=f"p < 0.05 threshold ({thr:.0%})")
    ax.set_xticks(range(len(subjects)))
    ax.set_xticklabels(subjects)
    ax.set_xlabel("subject")
    ax.set_ylabel("test accuracy (mean over seeds, bars = std over seeds)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=8)
    ax.set_title("Accuracy per subject")
    fig.tight_layout()
    fig.savefig(PLOTS / "accuracy_per_subject.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_boxplot(all_means):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    models = list(all_means)
    data = [list(all_means[m].values()) for m in models]
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(models) + 1))
    ax.set_xticklabels(models)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        ax.scatter(i + 1 + rng.uniform(-0.08, 0.08, len(d)), d, color="k", s=18, zorder=3)
    if len(models) == 2:                   # paired lines per subject
        common = sorted(set(all_means[models[0]]) & set(all_means[models[1]]))
        for s in common:
            ax.plot([1, 2], [all_means[models[0]][s], all_means[models[1]][s]],
                    color="gray", lw=0.6, alpha=0.6)
    ax.axhline(CHANCE, color="gray", ls="--")
    ax.set_ylabel("accuracy per subject (mean over seeds)")
    ax.set_ylim(0.3, 1.0)
    ax.set_title("Accuracy across subjects")
    fig.tight_layout()
    fig.savefig(PLOTS / "accuracy_boxplot.png", dpi=150)
    plt.close(fig)


def plot_confusion(model, data):
    cm = np.zeros((2, 2), dtype=int)
    for t, p in data.values():
        for a, b in zip(t, p):
            cm[a, b] += 1
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{norm[i, j]:.0%}\n(n={cm[i, j]})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks([0, 1]); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{model}: confusion matrix (all subjects)")
    fig.tight_layout()
    fig.savefig(PLOTS / f"confusion_{model}.png", dpi=150)
    plt.close(fig)


def mean_curve(curves):
    """Mean over runs per epoch. Runs stop at different epochs (early stopping), so we only
    plot epochs where at least half of the runs are still training."""
    length = max(len(c) for c in curves)
    arr = np.full((len(curves), length), np.nan)
    for i, c in enumerate(curves):
        arr[i, :len(c)] = c
    alive = (~np.isnan(arr)).sum(axis=0) >= 0.5 * len(curves)
    return np.nanmean(arr[:, alive], axis=0)


def plot_learning_curves(model, history, pvals):
    groups = {"above chance": [s for s, p in pvals.items() if p < ALPHA],
              "at chance": [s for s, p in pvals.items() if p >= ALPHA]}
    colors = {"above chance": "tab:green", "at chance": "tab:red"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, subs in groups.items():
        runs = [h for (s, _, _), h in history.items() if s in subs]
        if not runs:
            continue
        label = f"{name} (subjects {', '.join(map(str, sorted(subs)))})"
        for ax, kind in zip(axes, ["loss", "acc"]):
            ax.plot(mean_curve([r[f"train_{kind}"] for r in runs]),
                    color=colors[name], ls="--", label=f"train, {label}")
            ax.plot(mean_curve([r[f"val_{kind}"] for r in runs]),
                    color=colors[name], ls="-", label=f"val, {label}")
    axes[0].set_ylabel("loss"); axes[1].set_ylabel("accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[1].axhline(CHANCE, color="gray", ls=":")
    axes[0].legend(fontsize=6)
    fig.suptitle(f"{model}: learning curves (mean over folds and seeds)")
    fig.tight_layout()
    fig.savefig(PLOTS / f"learning_curves_{model}.png", dpi=150)
    plt.close(fig)


def plot_subject_curves(models, subject, seed, fold):
    """Accuracy and loss of every model for ONE subject (solid = train, dashed = validation).
    fold >= 0: a single training run. fold = -1: mean over the 5 folds.
    A dotted vertical line marks the epoch whose weights were restored (lowest val loss)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    plotted = False
    for i, m in enumerate(models):
        runs = {k: h for k, h in load_history(m).items() if k[0] == subject and k[1] == seed}
        if fold >= 0:
            runs = {k: h for k, h in runs.items() if k[2] == fold}
        if not runs:
            print(f"No history for {m}, subject {subject}, seed {seed}, fold {fold}")
            continue
        plotted = True
        for ax, kind in zip(axes, ["acc", "loss"]):
            for split, ls in [("train", "-"), ("val", "--")]:
                curves = [h[f"{split}_{kind}"] for h in runs.values()]
                y = curves[0] if len(curves) == 1 else mean_curve(curves)
                ax.plot(y, color=f"C{i}", ls=ls, label=f"{m} {split}")
        if len(runs) == 1:
            best = int(np.argmin(next(iter(runs.values()))["val_loss"]))
            for ax in axes:
                ax.axvline(best, color=f"C{i}", ls=":", alpha=0.5)
    if not plotted:
        plt.close(fig)
        return
    axes[0].axhline(CHANCE, color="gray", ls=":")
    axes[0].set_ylabel("accuracy")
    axes[1].set_ylabel("cross-entropy loss")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    where = "mean of 5 folds" if fold < 0 else f"fold {fold}"
    fig.suptitle(f"Learning curves, subject {subject:02d} (seed {seed}, {where})")
    fig.tight_layout()
    fig.savefig(PLOTS / f"learning_curves_subject{subject:02d}.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------- main
def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0, help="-1 = mean over folds")
    args = parser.parse_args()
    models = args.models or sorted(
        p.stem.replace("predictions_", "") for p in RESULTS.glob("predictions_*.csv"))
    if not models:
        sys.exit("No results/predictions_*.csv found. Run from the project root.")

    print("Models found:", models)
    all_acc, all_means, ns, rows = {}, {}, {}, []
    for m in models:
        data = load_predictions(m)
        acc, n = subject_accuracies(data)
        means, pvals = summarize(m, acc, n)
        all_acc[m], all_means[m], ns[m] = acc, means, n

        plot_confusion(m, data)
        if (RESULTS / f"history_{m}.csv").exists():
            plot_learning_curves(m, load_history(m), pvals)
        rows += [[m, s, means[s], np.std(acc[s]), pvals[s]] for s in sorted(acc)]

    plot_subject_bars(all_acc, ns)
    plot_subject_curves([m for m in models if (RESULTS / f"history_{m}.csv").exists()],
                        args.subject, args.seed, args.fold)
    plot_boxplot(all_means)

    if len(models) == 2:
        a, b = models
        common = sorted(set(all_means[a]) & set(all_means[b]))
        xa = np.array([all_means[a][s] for s in common])
        xb = np.array([all_means[b][s] for s in common])
        print(f"\n=== {a} vs {b} ===  paired by subject (n = {len(common)})")
        print(f"mean {a} {xa.mean():.3f} | mean {b} {xb.mean():.3f} | "
              f"mean difference {np.mean(xa - xb):+.3f}")
        if np.allclose(xa, xb):
            print("Results are identical: is one model a copy of the other? "
                  "Move backup files out of results/.")
        else:
            w = stats.wilcoxon(xa, xb)
            print(f"Wilcoxon signed-rank (two-sided): p = {w.pvalue:.4f}")
        if len(common) < 6:
            print("Note: with fewer than 6 subjects the test can never reach p < 0.05.")

    with open(RESULTS / "subject_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "subject", "mean_acc", "std_over_seeds", "p_binomial"])
        w.writerows(rows)
    print(f"\nPlots saved in {PLOTS}/")


if __name__ == "__main__":
    main()