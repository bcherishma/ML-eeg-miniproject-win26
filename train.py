import copy

import numpy as np
import torch
import torch.nn as nn

from data_utils import load_subject
from splits import get_folds, split_val
from results import save_predictions, save_history

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CRITERION = nn.CrossEntropyLoss()


def to_tensors(X, y):
    return (torch.tensor(X, dtype=torch.float32, device=DEVICE),
            torch.tensor(y, dtype=torch.long, device=DEVICE))


@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    logits = model(X)
    loss = CRITERION(logits, y).item()
    pred = logits.argmax(dim=1)
    acc = (pred == y).float().mean().item()
    return loss, acc, pred.cpu().numpy()


def train_model(model, X_tr, y_tr, X_val, y_val,
                max_epochs=200, lr=1e-3, batch_size=16, patience=25):
    """Adam + early stopping on validation loss.
    Returns the model with the best validation weights restored, and the history."""
    model.to(DEVICE)
    X_tr, y_tr = to_tensors(X_tr, y_tr)
    X_val, y_val = to_tensors(X_val, y_val)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state, wait = float("inf"), None, 0

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=DEVICE)
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:                  # BatchNorm cannot train on a batch of 1
                continue
            optimizer.zero_grad()
            CRITERION(model(X_tr[idx]), y_tr[idx]).backward()
            optimizer.step()
            if hasattr(model, "apply_max_norm"):
                model.apply_max_norm()

        tr_loss, tr_acc, _ = evaluate(model, X_tr, y_tr)
        val_loss, val_acc, _ = evaluate(model, X_val, y_val)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val:
            best_val, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, history


def run_subject(model_name, build_model, subject, seeds=(0, 1, 2, 3, 4), **train_kwargs):
    """5-fold CV x seeds for one subject. Saves predictions and histories.
    Returns the mean test accuracy."""
    X, y = load_subject(subject)
    accs = []

    for seed in seeds:
        for fold, X_train, y_train, X_test, y_test in get_folds(X, y, seed=seed):
            X_tr, y_tr, X_val, y_val = split_val(X_train, y_train, seed=seed)

            torch.manual_seed(seed * 100 + fold)   # seeds weight init AND batch shuffling
            model = build_model()
            model, history = train_model(model, X_tr, y_tr, X_val, y_val, **train_kwargs)

            _, acc, y_pred = evaluate(model, *to_tensors(X_test, y_test))
            accs.append(acc)

            save_predictions(model_name, subject, seed, fold, y_test, y_pred)
            save_history(model_name, subject, seed, fold, history)
            print(f"  seed {seed} fold {fold}: test acc {acc:.3f}")

    print(f"subject {subject}: mean test acc = {np.mean(accs):.3f}")
    return float(np.mean(accs))