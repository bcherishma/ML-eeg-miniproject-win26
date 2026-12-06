from sklearn.model_selection import StratifiedKFold, train_test_split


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


def split_val(X_train, y_train, seed, val_size=0.2):
    """Split a training set into train and validation parts (stratified, seeded).

    Use this on the output of get_folds, never on the test fold.
    Returns X_tr, y_tr, X_val, y_val.
    """
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=val_size, stratify=y_train, random_state=seed,
    )
    return X_tr, y_tr, X_val, y_val