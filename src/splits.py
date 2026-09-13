"""Train / calibration / test partitions, and an audit that says how hard each one is.

A split is a claim about what the model will be asked to do. Three claims are tested:

random    "the next molecule looks like the ones I trained on". Optimistic and the
          default in most tutorials. Reported only as a reference point.
scaffold  "the next molecule has a ring system I have never seen". Bemis-Murcko
          scaffolds are assigned whole to one side, so no scaffold spans the split.
temporal  "the next molecule is from a paper published after I trained". The closest
          thing to prospective use, using each compound's EARLIEST document year.

The important, unglamorous part is `audit_split`. "Scaffold split" is a label, not a
difficulty. Two scaffold splits of the same data can differ hugely in how far the model
must extrapolate, because Bemis-Murcko groups by ring skeleton and a matched pair that
differs by one ring nitrogen lands in different scaffolds. So every split reports:
  - median nearest-neighbour Tanimoto from each test compound to the training set
  - the fraction of test compounds with a training neighbour above 0.7
  - hard assertions that no dedup key and no scaffold crosses the boundary
Those two numbers tell a reader more than the name of the protocol does.

One more non-obvious rule. The conformal CALIBRATION set is carved under the SAME
protocol as the test set: held-out scaffolds for a scaffold split, an intermediate time
window for a temporal split. A randomly drawn calibration set would consist of molecules
similar to the training data, the residuals measured on it would be too small, and the
nominal 90% prediction intervals would cover far less than 90% of new scaffolds. This is
the mistake that silently breaks most conformal implementations.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .features import nearest_neighbour_similarity

log = logging.getLogger(__name__)


class LeakageError(AssertionError):
    """Raised when a split would put the same compound or scaffold on both sides."""


@dataclass(frozen=True)
class Split:
    protocol: str
    seed: int
    train_idx: NDArray[np.int_]
    calib_idx: NDArray[np.int_]
    test_idx: NDArray[np.int_]
    group_ids: NDArray[np.int_]  # scaffold ids: used for grouped inner CV during tuning

    @property
    def name(self) -> str:
        return f"{self.protocol}_seed{self.seed}"


@dataclass(frozen=True)
class SplitAudit:
    protocol: str
    seed: int
    n_train: int
    n_calib: int
    n_test: int
    key_overlap: int
    scaffold_overlap: int
    median_nn_tanimoto: float
    frac_nn_above_0_7: float
    mean_pic50_train: float
    mean_pic50_test: float
    max_train_year: float
    min_test_year: float

    def as_row(self) -> dict[str, float | int | str]:
        return {
            "protocol": self.protocol, "seed": self.seed,
            "n_train": self.n_train, "n_calib": self.n_calib, "n_test": self.n_test,
            "key_overlap": self.key_overlap, "scaffold_overlap": self.scaffold_overlap,
            "median_nn_tanimoto": round(self.median_nn_tanimoto, 4),
            "frac_nn_above_0.7": round(self.frac_nn_above_0_7, 4),
            "mean_pic50_train": round(self.mean_pic50_train, 3),
            "mean_pic50_test": round(self.mean_pic50_test, 3),
            "max_train_year": self.max_train_year, "min_test_year": self.min_test_year,
        }


def _as_split(protocol: str, seed: int, train: Sequence[int], calib: Sequence[int],
              test: Sequence[int], groups: NDArray[np.int_]) -> Split:
    return Split(protocol, seed, np.asarray(train, dtype=np.int64),
                 np.asarray(calib, dtype=np.int64), np.asarray(test, dtype=np.int64), groups)


def scaffold_groups(scaffolds: Sequence[str]) -> NDArray[np.int_]:
    codes, _ = pd.factorize(pd.Series(list(scaffolds)))
    return codes.astype(np.int64)


def random_split(n: int, groups: NDArray[np.int_], fracs: tuple[float, float, float],
                 seed: int) -> Split:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(round(fracs[0] * n))
    n_cal = int(round(fracs[1] * n))
    return _as_split("random", seed, perm[:n_tr], perm[n_tr:n_tr + n_cal], perm[n_tr + n_cal:], groups)


def scaffold_split(scaffolds: Sequence[str], fracs: tuple[float, float, float], seed: int) -> Split:
    """Assign whole scaffold groups, largest first, to whichever bucket is furthest below quota.

    Largest-first ("balanced") assignment keeps the requested proportions achievable:
    a greedy pass over shuffled groups would otherwise overshoot as soon as it hit the
    one enormous scaffold group that public hERG data always contains (unsubstituted
    benzene-like cores, and the empty scaffold of acyclic molecules).
    """
    groups = scaffold_groups(scaffolds)
    n = len(groups)
    rng = np.random.default_rng(seed)
    members: dict[int, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(int(g), []).append(i)

    order = sorted(members, key=lambda g: (-len(members[g]), rng.random()))
    quotas = np.array(fracs) * n
    buckets: list[list[int]] = [[], [], []]
    for g in order:
        deficit = quotas - np.array([len(b) for b in buckets])
        buckets[int(np.argmax(deficit))].extend(members[g])
    return _as_split("scaffold", seed, buckets[0], buckets[1], buckets[2], groups)


def temporal_split(years: Sequence[float], groups: NDArray[np.int_], train_max_year: int,
                   calib_years: tuple[int, int], seed: int) -> Split:
    """Train on old papers, calibrate on the years in between, test on new papers.

    Compounds with no year are dropped from the split entirely rather than guessed into
    a bucket; the pipeline logs how many.
    """
    y = pd.Series(list(years), dtype="float64")
    train = np.flatnonzero((y <= train_max_year).to_numpy())
    calib = np.flatnonzero(y.between(calib_years[0], calib_years[1]).to_numpy())
    test = np.flatnonzero((y > calib_years[1]).to_numpy())
    n_missing = int(y.isna().sum())
    if n_missing:
        log.info("temporal split: %d compounds have no document year and are excluded", n_missing)
    return _as_split("temporal", seed, train, calib, test, groups)


def build_splits(df: pd.DataFrame, scaffolds: Sequence[str], cfg: dict) -> list[Split]:
    """Every configured protocol x seed. Seeds only change the random and scaffold splits;
    the temporal split is deterministic, so it is emitted once."""
    s = cfg["splits"]
    fracs = (s["frac_train"], s["frac_calib"], s["frac_test"])
    groups = scaffold_groups(scaffolds)
    n = len(df)
    out: list[Split] = []
    for seed_offset in range(s["n_seeds"]):
        seed = cfg["seed"] + seed_offset
        for protocol in s["protocols"]:
            if protocol == "random":
                out.append(random_split(n, groups, fracs, seed))
            elif protocol == "scaffold":
                out.append(scaffold_split(scaffolds, fracs, seed))
            elif protocol == "temporal":
                if seed_offset == 0:  # deterministic: one seed is all there is
                    out.append(temporal_split(df["first_document_year"], groups,
                                              s["temporal"]["train_max_year"],
                                              tuple(s["temporal"]["calib_years"]), seed))
            else:
                raise ValueError(f"unknown split protocol: {protocol}")
    return out


def audit_split(split: Split, df: pd.DataFrame, bitvects: Sequence, keys: Sequence[str],
                scaffolds: Sequence[str]) -> SplitAudit:
    """Measure the split, then assert the things that must never happen."""
    tr, cal, te = split.train_idx, split.calib_idx, split.test_idx
    keys_arr, scaf_arr = np.asarray(keys), np.asarray(scaffolds)

    key_overlap = len(set(keys_arr[tr]) & set(keys_arr[te]))
    if split.protocol == "scaffold":
        scaffold_overlap = len(set(scaf_arr[tr]) & set(scaf_arr[te]))
    else:
        scaffold_overlap = -1  # not applicable; random/temporal splits may share scaffolds

    if len(te) and len(tr):
        nn = nearest_neighbour_similarity([bitvects[i] for i in te], [bitvects[i] for i in tr])
        median_nn, frac_high = float(np.median(nn)), float((nn > 0.7).mean())
    else:
        median_nn, frac_high = float("nan"), float("nan")

    years = pd.Series(df["first_document_year"].to_numpy(), dtype="float64")
    audit = SplitAudit(
        protocol=split.protocol, seed=split.seed,
        n_train=len(tr), n_calib=len(cal), n_test=len(te),
        key_overlap=key_overlap, scaffold_overlap=scaffold_overlap,
        median_nn_tanimoto=median_nn, frac_nn_above_0_7=frac_high,
        mean_pic50_train=float(df["pic50"].to_numpy()[tr].mean()) if len(tr) else float("nan"),
        mean_pic50_test=float(df["pic50"].to_numpy()[te].mean()) if len(te) else float("nan"),
        max_train_year=float(years.to_numpy()[tr].max()) if len(tr) else float("nan"),
        min_test_year=float(np.nanmin(years.to_numpy()[te])) if len(te) else float("nan"),
    )
    assert_no_leakage(audit)
    return audit


def assert_no_leakage(audit: SplitAudit) -> None:
    if audit.key_overlap:
        raise LeakageError(
            f"{audit.protocol} seed {audit.seed}: {audit.key_overlap} compounds appear in "
            "both train and test. Aggregate to one row per compound before splitting."
        )
    if audit.protocol == "scaffold" and audit.scaffold_overlap > 0:
        raise LeakageError(
            f"scaffold seed {audit.seed}: {audit.scaffold_overlap} scaffolds span train and test."
        )
    if min(audit.n_train, audit.n_calib, audit.n_test) == 0:
        raise LeakageError(f"{audit.protocol} seed {audit.seed}: an empty partition")
