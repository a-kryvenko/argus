"""Fit vintage versions of the registered six-head DLinear speed architecture."""

import copy

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .plasma_data import HOUR, LEADS, ROOT, STORE, jan, observations

SEGMENTS = ((-1368, -1176), (-720, -528), (-72, 0))
OFFSETS = np.concatenate([np.arange(a, b + 1) for a, b in SEGMENTS])
BUCKETS = ((1, 6), (7, 12), (13, 24), (25, 48), (49, 96), (97, 120))


def histories(v: pd.Series, idx: pd.DatetimeIndex) -> np.ndarray:
    pos = v.index.get_indexer(idx)
    if (pos + OFFSETS.min() < 0).any():
        raise ValueError("Incomplete training history")
    return v.shift(1).ffill(limit=24).to_numpy()[pos[:, None] + OFFSETS]


def design(
    x: np.ndarray, mean: float, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(
        ((x.astype("float32") - np.float32(mean)) / np.float32(scale)).astype("float32")
    )
    chunks = x.unsqueeze(1).split([b - a + 1 for a, b in SEGMENTS], dim=2)
    trend = torch.cat(
        [F.avg_pool1d(F.pad(z, (6, 6), mode="replicate"), 13, 1) for z in chunks], dim=2
    ).squeeze(1)
    return trend, x - trend


def arrays(
    v: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    stride: int,
    mean: float,
    scale: float,
) -> tuple:
    issues = pd.date_range(start, end - HOUR, freq=f"{stride}h")
    x = histories(v, issues)
    valid = np.isfinite(x).all(axis=1)
    issues, x = issues[valid], x[valid]
    positions = v.index.get_indexer(issues)
    offsets = np.arange(1, 121)
    y = v.to_numpy()[positions[:, None] + offsets]
    y[positions[:, None] + offsets >= v.index.get_loc(end)] = np.nan
    trends, cycles = design(x, mean, scale)
    return (
        trends,
        cycles,
        torch.from_numpy(
            ((y.astype("float32") - np.float32(mean)) / np.float32(scale))
        ),
    )


def train(v: pd.Series, year: int) -> None:
    out = STORE / f"speed_dlinear_{year}.joblib"
    if year == 2026:
        return
    torch.set_num_threads(2)
    cutoff = jan(year - 1)
    values = v.loc[(v.index >= jan(2011)) & (v.index < cutoff)].dropna()
    mean, scale = values.mean(), values.std(ddof=0)
    train_arrays = arrays(v, jan(2011), cutoff, 6, mean, scale)
    select = arrays(v, cutoff, pd.Timestamp(year - 1, 10, 1, tz="UTC"), 1, mean, scale)
    params = {}
    selected = {}
    for first, last in BUCKETS:
        if not any(first <= h <= last for h in LEADS):
            continue

        def sliced(dataset):
            t, s, y = dataset
            y = y[:, first - 1 : last]
            good = torch.isfinite(y).any(1)
            return t[good], s[good], y[good]

        x, z, y = sliced(train_arrays)
        xv, zv, yv = sliced(select)
        torch.manual_seed(42)
        trend, cycle = (
            nn.Linear(x.shape[1], last - first + 1),
            nn.Linear(x.shape[1], last - first + 1),
        )
        for layer in (trend, cycle):
            nn.init.constant_(layer.weight, 1 / x.shape[1])
            nn.init.zeros_(layer.bias)
        optimizer = torch.optim.Adam(
            [*trend.parameters(), *cycle.parameters()], lr=0.0003
        )
        rng = np.random.default_rng(42)
        best = np.inf
        checkpoint = None
        best_epoch = 0
        for epoch in range(1, 151):
            for batch in np.array_split(
                rng.permutation(len(y)), np.arange(128, len(y), 128)
            ):
                pred = trend(x[batch]) + cycle(z[batch])
                target = y[batch]
                valid = torch.isfinite(target)
                loss = (pred[valid] - target[valid]).abs().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                error = float((trend(xv) + cycle(zv) - yv).abs().nanmean())
            if error < best:
                best, best_epoch = error, epoch
                checkpoint = [
                    copy.deepcopy(layer.state_dict()) for layer in (trend, cycle)
                ]
            if epoch - best_epoch >= 20:
                break
        for layer, state in zip((trend, cycle), checkpoint, strict=True):
            layer.load_state_dict(state)
        with torch.no_grad():
            identity = np.eye(len(OFFSETS), dtype="float32")
            # Fold normalized linear coordinates directly; no normalization during folding.
            t, s = design(identity, 0.0, 1.0)
            intercept = (trend.bias + cycle.bias).numpy()
            w = (trend(t) + cycle(s)).numpy().T - intercept[:, None]
        for lead in range(first, last + 1):
            if first <= lead <= last:
                params[lead] = (w[lead - first].copy(), float(intercept[lead - first]))
        selected[f"{first}-{last}"] = best_epoch
        print(year, first, last, "selected", best_epoch, flush=True)
    joblib.dump(
        {"mean": mean, "scale": scale, "params": params, "epochs": selected}, out
    )


def forecast(v: pd.Series, year: int, idx: pd.DatetimeIndex, lead: int) -> np.ndarray:
    if year == 2026:
        b = joblib.load(ROOT / "data/models/argus-plasma-speed-dlinear-2026-v2.joblib")
        mean, scale = b["settings"]["mean"][0], b["settings"]["std"][0]
        w, intercept = b["weights"][lead - 1], b["bias"][lead - 1]
    else:
        b = joblib.load(STORE / f"speed_dlinear_{year}.joblib")
        mean, scale = b["mean"], b["scale"]
        w, intercept = b["params"][lead]
    x = histories(v, idx).astype("float32")
    mean, scale = np.float32(mean), np.float32(scale)
    return np.maximum(((x - mean) / scale @ w + intercept) * scale + mean, 0.0)


if __name__ == "__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    data = observations()
    for year in (2024, 2025):
        train(data.v, year)
