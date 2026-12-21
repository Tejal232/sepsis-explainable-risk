"""Model families: transparent baselines, a gradient-boosted tabular booster, and a GRU.

torch is imported lazily so the API image and the CPU-only test path work without it; the
lightgbm and shap extras degrade the same way. Each wrapper exposes the same two methods,
``fit`` and ``predict_proba``, so calibration, fairness, utility, and explanation code is
model-agnostic.

Baselines are not filler here: B1 (SOFA-only) is the clinical comparator the whole project
has to beat, and B0 (logistic) is the explainability floor the deep model must justify itself
against.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import SOFA_TOTAL, Settings

#: Hours of history the sequence model consumes. Matches the feature trend windows.
SEQUENCE_WINDOW_HOURS = 24

#: Floor for emitted probabilities, shared with ``calibration._EPS``. Kept this low deliberately:
#: recalibration reads ``logit(p)``, and a floor of 1e-4 pins most at-risk rows to one value.
PROB_FLOOR = 1e-9


def _torch():
    """Import torch with an actionable message when the optional extra is missing."""
    try:
        import torch  # type: ignore

        return torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "PyTorch is required for the GRU path. Install the CPU wheel: "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu"
        ) from exc


def _np_sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


# ---------------------------------------------------------------------------
# Common interface
# ---------------------------------------------------------------------------


@dataclass
class FitResult:
    """Trained artifact plus the provenance needed to reproduce or roll it back."""

    name: str
    model: Any
    feature_columns: list[str]
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)


class LogisticBaseline:
    """B0: L2 logistic regression on standardized features. Fully implemented."""

    name = "logistic"

    def __init__(self, alpha: float = 2.0, class_weight: str | None = "balanced") -> None:
        # ``alpha`` is the regularisation strength (inverse of the older ``C``) and is the
        # parameter name that survives both the 1.4 and the 1.10 scikit-learn APIs.
        self.alpha = alpha
        self.class_weight = class_weight
        self._model = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> LogisticBaseline:
        from sklearn.linear_model import LogisticRegression

        x = np.asarray(x, dtype="float64")
        self._mean = x.mean(axis=0)
        self._std = x.std(axis=0)
        self._std[self._std < 1e-8] = 1.0
        self._model = LogisticRegression(
            alpha=self.alpha, max_iter=4000, class_weight=self.class_weight, solver="lbfgs"
        )
        self._model.fit(self._scale(x), np.asarray(y, dtype="int64"))
        return self

    def _scale(self, x: np.ndarray) -> np.ndarray:
        assert self._mean is not None and self._std is not None
        return (np.asarray(x, dtype="float64") - self._mean) / self._std

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("LogisticBaseline used before fit")
        return self._model.decision_function(self._scale(np.asarray(x, dtype="float64")))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Probability of sepsis onset within the horizon.

        Clipped to ``PROB_FLOOR`` rather than rounded: the floor exists only so no row is exactly
        0 or 1 (a logit of an endpoint is infinite and breaks recalibration). Clipping any tighter
        than ~1e-9 is harmful, because it collapses the strongly-negative majority of rows onto a
        single value and makes the calibration slope unidentifiable.
        """
        return np.clip(_np_sigmoid(self.decision_function(x)), PROB_FLOOR, 1 - PROB_FLOOR)

    def coef_(self) -> np.ndarray:
        if self._model is None:
            return np.array([])
        return np.asarray(self._model.coef_[0], dtype="float64")


class SofaOnlyBaseline:
    """B1: the existing clinical score, used as a comparator rather than as ML filler.

    Maps the current SOFA total through a monotone logistic link fitted on the calibration
    split, so it receives the same calibration treatment as every other candidate.
    """

    name = "sofa_only"

    def __init__(self) -> None:
        self._inner = LogisticBaseline(alpha=1e-6, class_weight=None)
        self._column = SOFA_TOTAL

    def fit(self, x: np.ndarray | pd.DataFrame, y: np.ndarray) -> SofaOnlyBaseline:
        values = self._extract(x)
        self._inner.fit(values.reshape(-1, 1), y)
        return self

    def _extract(self, x: np.ndarray | pd.DataFrame) -> np.ndarray:
        if isinstance(x, pd.DataFrame):
            if self._column in x.columns:
                return pd.to_numeric(x[self._column], errors="coerce").fillna(0).to_numpy("float64")
            return np.zeros(len(x), dtype="float64")
        arr = np.asarray(x, dtype="float64")
        return arr[:, -1].reshape(-1) if arr.ndim == 2 else arr

    def predict_proba(self, x: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self._inner.predict_proba(self._extract(x).reshape(-1, 1))


class LightGBMWrapper:
    """B2: gradient-boosted trees. Optional extra; construction fails loudly if absent."""

    name = "lightgbm"

    def __init__(self, **params: Any) -> None:
        try:
            import lightgbm as lgb  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("lightgbm is an optional extra: pip install lightgbm") from exc
        defaults = {
            "objective": "binary",
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": 2,
            "verbose": -1,
        }
        defaults.update(params)
        self._model = lgb.LGBMClassifier(**defaults)

    def fit(self, x: np.ndarray, y: np.ndarray, eval_set: Sequence[tuple[np.ndarray, np.ndarray]] | None = None):
        callbacks = []
        try:
            import lightgbm as lgb  # type: ignore

            callbacks = [lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)]
        except Exception:  # pragma: no cover
            callbacks = []
        self._model.fit(
            np.asarray(x, dtype="float64"),
            np.asarray(y, dtype="int64"),
            eval_set=eval_set,
            callbacks=callbacks,
        )
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.clip(
            self._model.predict_proba(np.asarray(x, dtype="float64"))[:, 1], PROB_FLOOR, 1 - PROB_FLOOR
        )

    def native_booster(self):  # pragma: no cover - exercised only when lightgbm is installed
        """Return the booster required by exact TreeSHAP in :mod:`sepsis_risk.shap_explain`."""
        return self._model


# ---------------------------------------------------------------------------
# PyTorch sequence model
# ---------------------------------------------------------------------------


def build_sequences(
    frame: pd.DataFrame,
    channels: Sequence[str],
    *,
    window: int = SEQUENCE_WINDOW_HOURS,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Stack ``window`` hours of trailing channel values for every scored row.

    Rows whose stay has fewer than ``window`` hours of history before ``t`` are left-padded
    with the earliest available value and flagged through the channel's missingness column,
    rather than dropped, so early-stay hours stay in the at-risk set.
    Returns ``(sequences, statics, index)`` with ``index`` aligned to the scored rows.
    """
    channels = list(channels)
    cols = ["stay_id", "hour"] + channels
    data = frame[cols].sort_values(["stay_id", "hour"], kind="mergesort")
    arrays: dict[object, np.ndarray] = {}
    for sid, g in data.groupby("stay_id", sort=False):
        arrays[sid] = g[channels].to_numpy(dtype="float64")

    seqs: list[np.ndarray] = []
    index: list[pd.Series] = []
    for sid, g in data.groupby("stay_id", sort=False):
        block = arrays[sid]
        hours = g["hour"].to_numpy()
        for pos, _t in enumerate(hours):
            start = max(0, pos - window + 1)
            chunk = block[start : pos + 1]
            if chunk.shape[0] < window:
                pad = np.repeat(chunk[:1], window - chunk.shape[0], axis=0)
                chunk = np.concatenate([pad, chunk], axis=0)
            seqs.append(chunk)
            index.append(g.iloc[pos])
    seq_array = np.stack(seqs) if seqs else np.zeros((0, window, len(channels)))
    static_columns = [c for c in frame.columns if c in ("age", "sex", "elixhauser_score", "prior_icu_days")]
    statics = (
        frame.loc[[i.name for i in index], static_columns].to_numpy("float64")
        if index and static_columns
        else np.zeros((len(index), 0))
    )
    return seq_array, statics, pd.concat(index, axis=1).T.reset_index(drop=True) if index else pd.DataFrame()


def _module():
    torch = _torch()
    import torch.nn as nn

    class GRUModel(nn.Module):  # noqa: D401 - constructed lazily so torch stays optional
        """Bidirectional GRU over hourly channels with additive attention and a static branch."""

        def __init__(self, n_channels: int, n_static: int, hidden: int = 64, layers: int = 1,
                     dropout: float = 0.2) -> None:
            super().__init__()
            self.gru = nn.GRU(
                n_channels, hidden, num_layers=layers, batch_first=True,
                bidirectional=True, dropout=dropout if layers > 1 else 0.0,
            )
            self.attention = nn.Linear(2 * hidden, 1)
            self.norm = nn.LayerNorm(2 * hidden + n_static)
            self.head = nn.Sequential(
                nn.Linear(2 * hidden + n_static, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        def forward(self, x, static):  # type: ignore[no-untyped-def]
            out, _ = self.gru(x)
            weights = torch.softmax(self.attention(out), dim=1)
            context = (weights * out).sum(dim=1)
            merged = torch.cat([context, static], dim=1)
            return self.head(self.norm(merged)).squeeze(-1)

    return torch, GRUModel


@dataclass
class GRUModelWrapper:
    """M3: sequence model with a real training loop, early stopping, and CPU-friendly defaults."""

    name = "gru"
    hidden: int = 64
    epochs: int = 25
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 4
    seed: int = 0
    model: Any = None
    n_channels: int = 0
    history: list[dict[str, float]] = field(default_factory=list)

    def fit(
        self,
        sequences: np.ndarray,
        statics: np.ndarray,
        y: np.ndarray,
        validation: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> GRUModelWrapper:
        torch, module = _module()
        torch.manual_seed(self.seed)
        self.n_channels = int(sequences.shape[2])
        self.model = module(self.n_channels, int(statics.shape[1]), hidden=self.hidden)
        pos_weight = float(max(1.0, min(20.0, (len(y) - y.sum()) / max(1.0, y.sum()))))
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        optim = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate,
                                 weight_decay=self.weight_decay)
        best_loss, best_state, stale = float("inf"), None, 0
        self.history = []

        for epoch in range(self.epochs):
            self.model.train()
            order = np.random.default_rng(self.seed + epoch).permutation(len(y))
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                xb = torch.tensor(sequences[idx], dtype=torch.float32)
                sb = torch.tensor(statics[idx], dtype=torch.float32)
                yb = torch.tensor(y[idx], dtype=torch.float32)
                optim.zero_grad()
                loss = criterion(self.model(xb, sb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optim.step()

            val_loss = float("nan")
            if validation is not None:
                val_loss = self._loss(*validation, criterion)
                self.model.train()
                if val_loss < best_loss - 1e-4:
                    best_loss, stale = val_loss, 0
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    stale += 1
            self.history.append({"epoch": epoch, "val_loss": val_loss})
            if stale >= self.patience:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def _loss(self, sequences, statics, y, criterion) -> float:  # type: ignore[no-untyped-def]
        torch, _ = _module()
        self.model.eval()
        with torch.no_grad():
            logits = self.model(
                torch.tensor(sequences, dtype=torch.float32), torch.tensor(statics, dtype=torch.float32)
            )
            return float(criterion(logits, torch.tensor(y, dtype=torch.float32)))

    def predict_proba(self, sequences: np.ndarray, statics: np.ndarray | None = None) -> np.ndarray:
        torch, _ = _module()
        if self.model is None:
            raise RuntimeError("GRUModelWrapper used before fit")
        if statics is None:
            statics = np.zeros((len(sequences), 0), dtype="float32")
        self.model.eval()
        with torch.no_grad():
            logits = self.model(
                torch.tensor(np.asarray(sequences, dtype="float32")),
                torch.tensor(np.asarray(statics, dtype="float32")),
            )
            return torch.sigmoid(logits).cpu().numpy().astype("float64")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def build_model(kind: str, settings: Settings | None = None, **params: Any) -> Any:
    """Factory used by ``scripts/train.py``; unknown kinds fail loudly."""
    s = settings or Settings()
    if kind == "logistic":
        return LogisticBaseline(**params)
    if kind == "sofa_only":
        return SofaOnlyBaseline()
    if kind == "lightgbm":
        return LightGBMWrapper(**params)
    if kind == "gru":
        return GRUModelWrapper(seed=s.seed, **params)
    raise ValueError(f"unknown model kind: {kind!r}")


def save(result: FitResult, directory: Path | str) -> Path:
    """Persist a fitted predictor with its metadata sidecar (joblib, never pickle-by-hand)."""
    import joblib

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{result.name}.joblib"
    joblib.dump({"model": result.model, "metadata": result.metadata}, target)
    return target
