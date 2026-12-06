from data_utils import load_subject
from splits import get_folds

X, y = load_subject(1)

for fold, X_tr, y_tr, X_te, y_te in get_folds(X, y, seed=0):
    print(fold, X_tr.shape, X_te.shape, y_tr.mean().round(2), y_te.mean().round(2))

print(X_tr.mean(), X_tr.std())   # last fold, training data
print(X_te.mean(), X_te.std())   # last fold, test data