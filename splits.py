from sklearn.model_selection import StratifiedKFold


def normalize(X_train, X_test):
    # per-channel mean/std, computed on the training trials only
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True)
    return (X_train - mean) / std, (X_test - mean) / std


def get_folds(X, y, seed, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = normalize(X[train_idx], X[test_idx])
        yield fold, X_train, y[train_idx], X_test, y[test_idx]