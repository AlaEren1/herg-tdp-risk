"""Models, cheapest first, behind one interface: fit(X, y) / predict(X).

The ordering is the argument. A portfolio project that opens with a neural network has
skipped the only question that matters: does the complicated thing beat the simple thing?

global_mean      Predict the training mean for everything. This is the R^2 = 0 anchor.
                 Any metric that does not beat this is meaningless.
physchem_ridge   Ridge regression on ~15 physicochemical descriptors. The domain
                 baseline: the classical hERG pharmacophore says lipophilic bases block
                 the channel, so how far does lipophilicity plus a basic-amine proxy get
                 you on its own?
knn_tanimoto     Similarity-weighted k-nearest-neighbour on Morgan fingerprints. The
                 baseline most papers skip and every reviewer asks about: is the model
                 doing anything more than looking up the nearest known analogue?
random_forest    Fingerprints + descriptors. Robust, no tuning needed to be respectable.
hist_gb          Histogram gradient boosting (same family as LightGBM/XGBoost, but it
                 ships with scikit-learn, so the repo has one less dependency that can
                 fail to build). The expected strongest model at this data size.
mlp              PyTorch multilayer perceptron on fingerprints, with an explicit training
                 loop, AdamW, dropout and early stopping. Included because deep learning
                 is where the field is going and because a hand-written loop is worth
                 more than a library call - not because it is expected to win. At ~10k
                 molecules with ECFP4 features, the literature has gradient boosting at
                 or above neural nets on this kind of endpoint. If it loses, that is the
                 result, and it is reported as such.

LEAKAGE RULE, and it is the only rule that cannot bend: every transformation that learns
anything from data - imputation of missing descriptors, scaling, the early-stopping split
- happens INSIDE fit(), on the rows fit() was given. Nothing is fitted on the full
dataset before splitting. `tests/test_no_leakage.py` verifies this by poisoning the test
rows with absurd values and checking that predictions do not move.
"""
from __future__ import annotations

import logging
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FeatureMatrix, topk_tanimoto

log = logging.getLogger(__name__)


class Regressor(Protocol):
    name: str

    def fit(self, X: FeatureMatrix, y: NDArray[np.float64]) -> "Regressor": ...
    def predict(self, X: FeatureMatrix) -> NDArray[np.float64]: ...


def _stack(X: FeatureMatrix) -> NDArray[np.float64]:
    """Fingerprint counts next to descriptors, as one dense matrix for the tree models."""
    return np.hstack([X.morgan.astype(np.float64), X.descriptors])


class GlobalMean:
    name = "global_mean"

    def fit(self, X: FeatureMatrix, y: NDArray[np.float64]) -> "GlobalMean":
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: FeatureMatrix) -> NDArray[np.float64]:
        return np.full(len(X), self.mean_, dtype=np.float64)


class PhyschemRidge:
    """Ridge on descriptors only. Imputer and scaler live inside the pipeline, so they
    are refitted on every training set and can never see a test row."""

    name = "physchem_ridge"

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, X: FeatureMatrix, y: NDArray[np.float64]) -> "PhyschemRidge":
        self.pipe_ = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=self.alpha)),
        ]).fit(X.descriptors, y)
        return self

    def predict(self, X: FeatureMatrix) -> NDArray[np.float64]:
        return self.pipe_.predict(X.descriptors)


class KNNTanimoto:
    """Similarity-weighted k-NN on Morgan fingerprints.

    Weight = Tanimoto similarity, so a near-identical analogue dominates the prediction.
    This is deliberately the simplest thing that exploits chemical similarity, and it is
    a surprisingly strong baseline on public data where analogue series are everywhere.
    """

    name = "knn_tanimoto"

    def __init__(self, k: int = 5) -> None:
        self.k = k

    def fit(self, X: FeatureMatrix, y: NDArray[np.float64]) -> "KNNTanimoto":
        self.train_fps_ = list(X.bitvects)
        self.train_y_ = np.asarray(y, dtype=np.float64)
        return self

    def predict(self, X: FeatureMatrix) -> NDArray[np.float64]:
        sims, idx = topk_tanimoto(X.bitvects, self.train_fps_, k=self.k)
        w = np.clip(sims.astype(np.float64), 1e-8, None)
        return (w * self.train_y_[idx]).sum(axis=1) / w.sum(axis=1)


class RandomForest:
    name = "random_forest"

    def __init__(self, **kw) -> None:
        self.kw = kw

    def fit(self, X: FeatureMatrix, y: NDArray[np.float64]) -> "RandomForest":
        self.imputer_ = SimpleImputer(strategy="median")
        Xm = self.imputer_.fit_transform(_stack(X))
        self.model_ = RandomForestRegressor(random_state=0, **self.kw).fit(Xm, y)
        return self

    def predict(self, X: FeatureMatrix) -> NDArray[np.float64]:
        return self.model_.predict(self.imputer_.transform(_stack(X)))


class HistGB:
    """Histogram gradient boosting. Handles NaNs natively, so no imputer is needed -
    missing descriptors are learned as their own branch direction."""

    name = "hist_gb"

    def __init__(self, **kw) -> None:
        self.kw = kw

    def fit(self, X: FeatureMatrix, y: NDArray[np.float64]) -> "HistGB":
        self.model_ = HistGradientBoostingRegressor(random_state=0, **self.kw).fit(_stack(X), y)
        return self

    def predict(self, X: FeatureMatrix) -> NDArray[np.float64]:
        return self.model_.predict(_stack(X))


class TorchMLP:
    """A small feed-forward net on fingerprint counts, written out rather than wrapped.

    Design notes that are worth being able to defend:
      - Input is log1p(counts). Raw Morgan counts are mostly zeros with occasional
        large values; log1p compresses that tail so no single substructure count
        dominates the first layer's gradients.
      - Early stopping uses a validation slice carved from the TRAINING rows inside
        fit(). It must not use the conformal calibration set: doing so would turn the
        calibration set into training data and silently destroy the coverage guarantee.
      - AdamW (decoupled weight decay) + dropout, because 2048 inputs and ~7k training
        rows overfit almost immediately otherwise.
      - The best weights seen on the validation slice are restored at the end, rather
        than whatever the last epoch happened to produce.
    """

    name = "mlp"

    def __init__(self, hidden: list[int], dropout: float, lr: float, weight_decay: float,
                 batch_size: int, max_epochs: int, patience: int, val_fraction: float,
                 seed: int = 0) -> None:
        self.cfg = dict(hidden=hidden, dropout=dropout, lr=lr, weight_decay=weight_decay,
                        batch_size=batch_size, max_epochs=max_epochs, patience=patience,
                        val_fraction=val_fraction, seed=seed)

    def _build(self, n_in: int):
        import torch.nn as nn

        layers: list = []
        prev = n_in
        for h in self.cfg["hidden"]:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.cfg["dropout"])]
            prev = h
        layers += [nn.Linear(prev, 1)]
        return nn.Sequential(*layers)

    def fit(self, X: FeatureMatrix, y: NDArray[np.float64]) -> "TorchMLP":
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.cfg["seed"])
        Xn = np.log1p(X.morgan.astype(np.float32))
        yn = np.asarray(y, dtype=np.float32)

        rng = np.random.default_rng(self.cfg["seed"])
        perm = rng.permutation(len(Xn))
        n_val = max(1, int(round(self.cfg["val_fraction"] * len(Xn))))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        # Target standardisation is fitted on the training slice only.
        self.y_mean_, self.y_std_ = float(yn[tr_idx].mean()), float(yn[tr_idx].std() or 1.0)
        yz = (yn - self.y_mean_) / self.y_std_

        ds = TensorDataset(torch.from_numpy(Xn[tr_idx]), torch.from_numpy(yz[tr_idx]).unsqueeze(1))
        loader = DataLoader(ds, batch_size=self.cfg["batch_size"], shuffle=True)
        Xva = torch.from_numpy(Xn[val_idx])
        yva = torch.from_numpy(yz[val_idx]).unsqueeze(1)

        self.model_ = self._build(Xn.shape[1])
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.cfg["lr"],
                                weight_decay=self.cfg["weight_decay"])
        loss_fn = torch.nn.MSELoss()

        best, best_state, bad = float("inf"), None, 0
        for epoch in range(self.cfg["max_epochs"]):
            self.model_.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(self.model_(xb), yb).backward()
                opt.step()
            self.model_.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.model_(Xva), yva))
            if val_loss < best - 1e-5:
                best, bad = val_loss, 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg["patience"]:
                    log.debug("mlp: early stop at epoch %d (best val MSE %.4f)", epoch, best)
                    break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.epochs_run_ = epoch + 1
        return self

    def predict(self, X: FeatureMatrix) -> NDArray[np.float64]:
        import torch

        self.model_.eval()
        Xn = torch.from_numpy(np.log1p(X.morgan.astype(np.float32)))
        with torch.no_grad():
            z = self.model_(Xn).squeeze(1).numpy()
        return (z * self.y_std_ + self.y_mean_).astype(np.float64)


def build_models(cfg: dict, seed: int) -> dict[str, "Regressor"]:
    """Instantiate exactly the models listed in config.yaml, fresh for each fit."""
    m = cfg["models"]
    factories = {
        "global_mean": lambda: GlobalMean(),
        "physchem_ridge": lambda: PhyschemRidge(**m["physchem_ridge"]),
        "knn_tanimoto": lambda: KNNTanimoto(**m["knn_tanimoto"]),
        "random_forest": lambda: RandomForest(**m["random_forest"]),
        "hist_gb": lambda: HistGB(**m["hist_gb"]),
        "mlp": lambda: TorchMLP(seed=seed, **m["mlp"]),
    }
    unknown = set(m["enabled"]) - set(factories)
    if unknown:
        raise ValueError(f"unknown models in config: {sorted(unknown)}")
    return {name: factories[name]() for name in m["enabled"]}
