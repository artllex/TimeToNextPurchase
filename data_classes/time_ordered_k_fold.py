from sklearn.model_selection._split import _BaseKFold
import numpy as np


class TimeOrderedKFold(_BaseKFold):
    def __init__(self, n_splits=5):
        super().__init__(n_splits=n_splits, shuffle=False, random_state=None)

    def split(self, X, y=None, groups=None):
        if "main_date" not in X.columns:
            raise ValueError("X must contain 'main_date' column for sorting.")

        sorted_idx = X.sort_values("main_date").index.to_numpy()
        self._sorted_index = sorted_idx

        fold_sizes = np.full(
            self.n_splits, len(sorted_idx) // self.n_splits, dtype=int)
        fold_sizes[:len(sorted_idx) % self.n_splits] += 1

        current = 0
        for fold_size in fold_sizes:
            val_idx = np.arange(current, current + fold_size)
            train_idx = np.setdiff1d(
                np.arange(len(sorted_idx)), val_idx, assume_unique=True)
            yield sorted_idx[train_idx], sorted_idx[val_idx]
            current += fold_size
