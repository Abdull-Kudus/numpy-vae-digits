"""scikit-learn digits as flat 64-vectors in [0, 1]."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_splits(seed=0, test_size=0.15, dtype=np.float32):
    d = load_digits()
    X = (d.data / 16.0).astype(dtype)
    y = d.target.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    return (X_tr, y_tr), (X_te, y_te)
