"""
margin_seq.py

Sequence models that predict, at every step of the long-hold FEA sweep
(fem_margin_data.load_margin_sweep), the margin to the state-dependent safe
current I_safe(T) and the probability that the tape is already past it. Uses
the GRU / Transformer / S4D backbones from seq_surrogates.py with their
per-step heads in their original roles (margin, breach_logit); the
per-episode I*/T* heads stay unused.

Losses (assumptions explicit):
- margin: interval loss. I* is only known to lie in a bracket, so each step's
  label is [margin_lo, margin_hi] (margin_lo = -inf above T*_lb, where only
  the upper bound holds); the loss is the squared distance outside the
  interval, zero inside it. Distances are scaled by MARGIN_SCALE = 0.05, so a
  5% miss weighs the same as ~1 nat of breach BCE.
- breach: BCE on steps whose sign is known (breach_known).
- Random-start cropping (training only, off by default): with probability
  crop_prob an episode starts at a random step up to crop_max_s in, keeping at
  least crop_min_len_s. Every ramped run starts at Ic, so without it "steps
  since the episode started" stands in for the ramp (2026-12-02 ramp-rate
  sweep: the breach alarm fired 5-8 steps in at every ramp rate). Crops that
  start past I_hi are known breaches from their first step, which also
  penalizes the GRU's warm-up delay. Early alarms inside the masked I* bracket
  stay unpenalized either way.
- Inputs default to runaway_seq.DEFAULT_FEATURES (I_A, asinh(V / 1 uV),
  T_surface_K). See fem_margin_data's docstring for why I_A makes the
  sub-T* margin trivial on this sweep.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from hts_tape_env.runaway_seq import (
    DEFAULT_FEATURES,
    V_REF_V,
    RunawayTrainResult,
    fit_sequence_model,
)
from hts_tape_env.seq_data import Normalizer
from hts_tape_env.seq_surrogates import build_model

MARGIN_SCALE = 0.05
NEAR_MARGIN = 0.05
_PER_STEP = ("t_s", "margin", "margin_lo", "margin_hi", "margin_two_sided",
             "breach", "breach_known")


_STEP_ARRAYS = ("X", "I_A") + _PER_STEP


class MarginEpisodeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, normalizer: Normalizer | None = None,
                 feature_cols=DEFAULT_FEATURES, crop_prob: float = 0.0,
                 crop_max_s: float = 10.0, crop_min_len_s: float = 1.0, seed: int = 0):
        self.feature_cols = list(feature_cols)
        self.crop_prob, self.crop_max_s, self.crop_min_len_s = crop_prob, crop_max_s, crop_min_len_s
        self.rng = np.random.default_rng(seed)
        self.normalizer = normalizer or Normalizer.fit(df, columns=self.feature_cols)
        self.episodes: list[dict] = []
        for episode_id, g in df.sort_values("step").groupby("episode_id", sort=True):
            self.episodes.append(dict(
                episode_id=int(episode_id),
                ratio=float(g["ratio"].iloc[0]),
                ramp_rate_A_s=float(g["ramp_rate_A_s"].iloc[0]) if "ramp_rate_A_s" in g else np.nan,
                outcome=str(g["outcome"].iloc[0]),
                I_A=g["I_A"].to_numpy(np.float32),   # raw, for alarm current (not a model input here)
                X=self.normalizer.transform(g[self.feature_cols].to_numpy(dtype=np.float32)),
                t_s=g["t_s"].to_numpy(np.float32),
                margin=g["margin_safe"].to_numpy(np.float32),
                margin_lo=g["margin_lo"].to_numpy(np.float32),
                margin_hi=g["margin_hi"].to_numpy(np.float32),
                margin_two_sided=g["margin_two_sided"].to_numpy(np.float32),
                breach=g["breach"].to_numpy(np.float32),
                breach_known=g["breach_known"].to_numpy(np.float32),
            ))

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> dict:
        e = self.episodes[idx]
        if self.crop_prob <= 0 or len(e["t_s"]) < 2 or self.rng.random() >= self.crop_prob:
            return e
        dt = float(e["t_s"][1] - e["t_s"][0])
        n = len(e["t_s"])
        max_k = min(int(round(self.crop_max_s / dt)), n - int(np.ceil(self.crop_min_len_s / dt)))
        if max_k < 1:
            return e
        k = int(self.rng.integers(1, max_k + 1))
        return {**e, **{key: e[key][k:] for key in _STEP_ARRAYS}}


def collate_margin(batch: list[dict]) -> dict:
    lengths = torch.tensor([len(e["X"]) for e in batch], dtype=torch.long)
    B, T = len(batch), int(lengths.max())
    X = torch.zeros(B, T, batch[0]["X"].shape[1])
    mask = torch.zeros(B, T, dtype=torch.bool)
    per_step = {k: torch.zeros(B, T) for k in _PER_STEP}
    for i, e in enumerate(batch):
        n = len(e["X"])
        X[i, :n] = torch.from_numpy(e["X"])
        mask[i, :n] = True
        for k in _PER_STEP:
            per_step[k][i, :n] = torch.from_numpy(e[k])
    return dict(X=X, mask=mask, lengths=lengths, **per_step)


class MarginModel(nn.Module):
    def __init__(self, arch: str, n_features: int, **backbone_kwargs):
        super().__init__()
        self.backbone = build_model(arch, n_features=n_features, **backbone_kwargs)

    def forward(self, X: torch.Tensor, lengths: torch.Tensor) -> dict:
        out = self.backbone(X, lengths)
        return {"margin": out["margin"], "breach_logit": out["breach_logit"]}


def margin_loss(out: dict, batch: dict, margin_weight: float = 1.0,
                breach_weight: float = 1.0) -> torch.Tensor:
    mask = batch["mask"].float()
    pred = out["margin"]
    lo = batch["margin_lo"]
    # margin_lo = -inf means no lower bound; where() keeps inf out of the graph.
    below = torch.where(torch.isfinite(lo), F.relu(lo - pred), torch.zeros_like(pred))
    above = F.relu(pred - batch["margin_hi"])
    sq = mask * ((below + above) / MARGIN_SCALE) ** 2
    loss_margin = sq.sum() / mask.sum().clamp(min=1.0)

    known = batch["breach_known"] * mask
    bce = F.binary_cross_entropy_with_logits(out["breach_logit"], batch["breach"], reduction="none")
    loss_breach = (bce * known).sum() / known.sum().clamp(min=1.0)
    return margin_weight * loss_margin + breach_weight * loss_breach


class MarginTrainResult(RunawayTrainResult):
    """Same checkpoint layout as RunawayTrainResult; load with load_margin_model."""


def load_margin_model(path: str | Path, device: str = "cpu") -> MarginTrainResult:
    bundle = torch.load(Path(path), map_location=device, weights_only=False)
    meta = bundle["meta"]
    model = MarginModel(bundle["arch"], len(meta["features"]), **meta["model_kwargs"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return MarginTrainResult(
        model=model, normalizer=Normalizer(mean=bundle["norm_mean"], std=bundle["norm_std"]),
        arch=bundle["arch"], metrics=bundle["metrics"], meta=meta)


def train_margin_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    arch: str = "gru",
    feature_cols=DEFAULT_FEATURES,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-3,
    margin_weight: float = 1.0,
    breach_weight: float = 1.0,
    patience: int = 20,
    seed: int = 42,
    crop_prob: float = 0.0,
    crop_max_s: float = 10.0,
    device: str | None = None,
    model_kwargs: dict | None = None,
    verbose: bool = True,
) -> MarginTrainResult:
    """Early-stops on (uncropped) val loss; metrics on val_df are attached to
    the result. crop_prob/crop_max_s: random-start cropping of training
    episodes (see module docstring)."""
    torch.manual_seed(seed)
    model_kwargs = dict(model_kwargs or {})
    train_ds = MarginEpisodeDataset(train_df, feature_cols=feature_cols, crop_prob=crop_prob,
                                    crop_max_s=crop_max_s, seed=seed)
    val_ds = MarginEpisodeDataset(val_df, normalizer=train_ds.normalizer, feature_cols=feature_cols)
    model, best_val, stopped_epoch = fit_sequence_model(
        MarginModel(arch, len(feature_cols), **model_kwargs), train_ds, val_ds, collate_margin,
        lambda out, batch: margin_loss(out, batch, margin_weight, breach_weight),
        epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, seed=seed,
        device=device, verbose=verbose)
    result = MarginTrainResult(
        model=model, normalizer=train_ds.normalizer, arch=arch, metrics={},
        meta={"features": list(feature_cols), "model_kwargs": model_kwargs,
              "crop_prob": crop_prob, "crop_max_s": crop_max_s,
              "margin_scale": MARGIN_SCALE, "v_ref_v": V_REF_V,
              "best_val_loss": best_val, "stopped_epoch": stopped_epoch})
    result.metrics = evaluate_margin_model(result, val_df)["metrics"]
    return result


def predict_episodes(result: MarginTrainResult, df: pd.DataFrame) -> list[dict]:
    """Per-episode dataset fields plus margin_pred and breach_prob arrays."""
    ds = MarginEpisodeDataset(df, normalizer=result.normalizer, feature_cols=result.meta["features"])
    dl = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_margin)
    preds = []
    with torch.no_grad():
        for batch in dl:
            out = result.model(batch["X"], batch["lengths"])
            margin = out["margin"].numpy()
            prob = torch.sigmoid(out["breach_logit"]).numpy()
            for i, n in enumerate(batch["lengths"].tolist()):
                preds.append(dict(margin_pred=margin[i, :n], breach_prob=prob[i, :n]))
    return [{**e, **p} for e, p in zip(ds.episodes, preds)]


def evaluate_margin_model(result: MarginTrainResult, df: pd.DataFrame,
                          alarm_threshold: float = 0.5) -> dict:
    """
    Per-step: fraction of steps predicted outside [margin_lo, margin_hi] and
    the mean miss outside it; margin MAE against the bracket-midpoint label on
    two-sided steps (all, and |margin| < NEAR_MARGIN; only meaningful once the
    bracket is narrow); upper-bound violation rate on T > T*_lb steps; breach
    AUROC/Brier on known steps. Per-episode: an alarm is the first step with
    breach_prob >= alarm_threshold. For runaway runs: detection, warning time
    before onset, and alarm delay after the first step whose breach label is
    known to be 1, i.e. I reaching the top of the I* bracket (negative = the
    alarm fired earlier, inside the bracket), and the transport current at the
    alarm (alarm_I_A: on a ramp, a model that reads the physics alarms at the
    same current whatever the ramp rate; one that times the ramp alarms at the
    same time instead). For stable runs: false alarm if any alarm lands on a
    known-safe step. Unresolved runs are counted, not scored. per_episode
    also carries ramp_rate_A_s and each run's outside-interval fraction.
    """
    episodes = predict_episodes(result, df)
    abs_err, near_err, viol, miss, y, p, rows = [], [], [], [], [], [], []
    for e in episodes:
        two = e["margin_two_sided"] > 0
        known = e["breach_known"] > 0
        pred = e["margin_pred"]
        err = np.abs(pred - e["margin"])
        abs_err.append(err[two])
        near_err.append(err[two & (np.abs(e["margin"]) < NEAR_MARGIN)])
        viol.append(pred[~two] > e["margin_hi"][~two])
        ep_miss = np.maximum(e["margin_lo"] - pred, 0) + np.maximum(pred - e["margin_hi"], 0)
        miss.append(ep_miss)
        y.append(e["breach"][known])
        p.append(e["breach_prob"][known])

        alarms = np.flatnonzero(e["breach_prob"] >= alarm_threshold)
        t_alarm = float(e["t_s"][alarms[0]]) if len(alarms) else np.nan
        # First step past I_safe that the labels are sure of (I >= I_hi, or hot
        # and above the bracket), not the midpoint crossing inside the bracket.
        crossed = np.flatnonzero((e["breach"] > 0) & known)
        t_breach = float(e["t_s"][crossed[0]]) if len(crossed) else np.nan
        safe_known = known & (e["breach"] == 0)
        rows.append(dict(
            episode_id=e["episode_id"], ratio=e["ratio"], ramp_rate_A_s=e["ramp_rate_A_s"],
            outcome=e["outcome"], t_breach_s=t_breach, t_alarm_s=t_alarm,
            alarm_I_A=float(e["I_A"][alarms[0]]) if len(alarms) else np.nan,
            outside_frac=float(np.mean(ep_miss > 0)),
            alarm_delay_s=t_alarm - t_breach,
            warning_s=float(e["t_s"][-1]) - t_alarm if e["outcome"] == "runaway" else np.nan,
            false_alarm=bool(np.any((e["breach_prob"] >= alarm_threshold) & safe_known)),
            final_margin=float(e["margin"][-1]), final_margin_pred=float(e["margin_pred"][-1]),
        ))

    def _cat(chunks):
        return np.concatenate(chunks) if chunks else np.array([])

    abs_err, near_err, viol, miss, y, p = map(_cat, (abs_err, near_err, viol, miss, y, p))
    per_episode = pd.DataFrame(rows)
    run = per_episode[per_episode["outcome"] == "runaway"]
    stable = per_episode[per_episode["outcome"] == "stable"]
    delays = run["alarm_delay_s"].dropna()

    def _stat(x, fn):
        return float(fn(x)) if len(x) else float("nan")

    metrics = {
        "n_runaway_episodes": int(len(run)),
        "n_stable_episodes": int(len(stable)),
        "n_unresolved_episodes": int((per_episode["outcome"] == "unresolved").sum()),
        "margin_outside_interval_rate": _stat(miss > 0, np.mean),
        "margin_mean_miss": _stat(miss, np.mean),
        "margin_mae": _stat(abs_err, np.mean),
        "margin_mae_near": _stat(near_err, np.mean),
        "margin_bound_violation_rate": _stat(viol, np.mean),
        "breach_auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "breach_brier": _stat((p - y) ** 2, np.mean),
        "detection_rate": _stat(run["t_alarm_s"].notna(), np.mean),
        "median_alarm_delay_s": _stat(delays, np.median),
        "median_alarm_I_A": _stat(run["alarm_I_A"].dropna(), np.median),
        "median_warning_s": _stat(run["warning_s"].dropna(), np.median),
        "false_alarm_rate": _stat(stable["false_alarm"], np.mean),
    }
    return {"metrics": metrics, "per_episode": per_episode}
