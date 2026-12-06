import numpy as np
from data_utils import load_subject

for subject in range(1, 11):
    X, y = load_subject(subject)
    print(subject, X.shape, np.bincount(y))