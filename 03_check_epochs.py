import numpy as np
from data_utils import load_subject

X, y = load_subject(1)
print(X.shape)         # expect (45, 64, 640)
print(np.bincount(y))  # expect [21 24]
print(X.std())         # tiny number, because MNE stores EEG in volts