"""
fem_margin_data.py

Per-step margin-to-I*(T) labels from the long-hold FEA sweep (local-FreeFEM
3D-slit electrothermal, condor/sweep_noheater_hold.sub run with a 60 s
post-ramp hold over the 801 no-heater ratios, exported to
runs_hold60/sweep.h5).

Target (docs/PROGRESS.md 2026-11-17): the state-dependent safe current
    I_safe(T) = max over T' >= T of I_eq(T'),
    margin_safe = (I_safe(T) - I) / I_safe(T),
where I_eq is the steady-state equilibrium current at hotspot temperature T.
I_safe(T) = I* for T <= T*, and follows the unstable branch down for T > T*.

What the sweep supports, and the assumptions used to label it:
- I* is the steady-state runaway current of THIS geometry (vacuum-held tape,
  cooled only through the LN2 x-end faces). It is bracketed by the highest
  hold current that settles and the lowest one that runs away.
- Run outcomes, from the resampled Tmax trace:
    runaway     Tmax reached threshold_K (default Tc = 90 K)
    stable      current held constant over the last 2 windows, and Tmax is
                slow (slope <= settle_eps_K_s over the last settle_window_s)
                and either decelerating (slope below the previous window's)
                or flat (slope <= SETTLE_FLAT_K_S, where the deceleration
                test is just noise). Slowness alone is not enough: just above
                I*, a run lingers near the saddle-node ghost before it
                accelerates.
    unresolved  neither within the observed window (critical slowing down
                near I*, or a run truncated by the wall-clock budget).
  Unresolved runs don't set the bracket; they stay in the data.
- I* is only known to lie in the bracket [I_lo, I_hi], and on the 60 s sweep
  that bracket is several % of Ic wide. So the margin label is an interval,
  not a point: for Tmax <= T*_lb,
      (I_lo - I)/I_lo <= margin_safe <= (I_hi - I)/I_hi,
  and the loss is zero anywhere inside it. margin_safe itself (computed at
  the bracket midpoint) is kept for reporting only. The bracket can be
  overridden (estimate_istar(bracket=...)), e.g. from restart runs that
  aren't in this file; the labels tighten as the bracket does.
- T* is not observed. T*_lb = the highest settled Tmax among stable runs at
  or below I_lo is a lower bound on it (T_eq rises monotonically along the
  stable branch to T*).
- The unstable branch (T > T*) is never visited by a ramp-and-hold run, so
  it isn't labeled. For Tmax > T*_lb only the upper bound survives
  (I_safe(T) <= I* <= I_hi): margin_lo = -inf. The cut uses T*_lb, not T*,
  which only drops some (still valid) lower bounds.
- T is the hotspot Tmax, which no instrument sees; the model has to infer it
  from V and the RTDs. Tmax is only a label source.
- breach = (I > I_safe(T)). Known 0 where margin_lo > 0, known 1 where
  margin_hi < 0, masked otherwise (I inside the bracket, or hot below I_lo).
- With T0 and the cooling fixed, I* is one constant, so below T*_lb the margin
  is a function of I alone. A model that gets I_A as input can learn that
  part trivially; the informative comparisons on this sweep are the
  no-current model and the T > T*_lb steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hts_tape_env.fem_runaway_data import T_RUNAWAY_K, load_runaway_sweep

HOLD_PATH = (Path.home() / "Downloads/local-FreeFEM/3D-slit/electrothermal/"
             "runs_hold60/sweep.h5")
HOLD_DT_S = 0.05            # hold dt grows to 1 s, so 10 ms adds only interpolated points
SETTLE_WINDOW_S = 5.0
SETTLE_EPS_K_S = 1e-3       # 1 mK/s
SETTLE_FLAT_K_S = 1e-4      # below this the slope is flat; deceleration is noise
HOLD_CURRENT_RTOL = 1e-3    # current must be this constant over the last 2 windows


@dataclass
class IStarEstimate:
    ratio_lo: float         # highest stable target I/Ic (or override)
    ratio_hi: float         # lowest runaway target I/Ic above ratio_lo (or override)
    istar_ratio: float      # bracket midpoint
    ic_A: float             # Ic from stable runs' held current / ratio
    istar_A: float          # midpoint [A], for reporting
    half_width_A: float     # bracket half-width [A]
    tstar_lb_K: float       # highest settled Tmax among stable runs <= ratio_lo
    n_runaway: int
    n_stable: int
    n_unresolved: int
    n_inversions: int       # runaway runs at or below ratio_lo (should be 0)
    n_stable_above: int     # stable runs at or above ratio_hi (should be 0)
    n_unresolved_outside: int  # unresolved runs outside the bracket
    overridden: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "IStarEstimate":
        """Inverse of to_dict, e.g. from a checkpoint's meta["istar"]."""
        return cls(**d)

    @property
    def istar_lo_A(self) -> float:
        return self.ratio_lo * self.ic_A

    @property
    def istar_hi_A(self) -> float:
        return self.ratio_hi * self.ic_A

    def to_dict(self) -> dict:
        return {k: (float(v) if isinstance(v, (float, np.floating)) else
                    bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
                for k, v in asdict(self).items()}


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(t, y, 1)[0]) if len(t) >= 2 else np.nan


def classify_runs(df: pd.DataFrame, settle_window_s: float = SETTLE_WINDOW_S,
                  settle_eps_K_s: float = SETTLE_EPS_K_S) -> pd.DataFrame:
    """One row per episode: outcome (runaway / stable / unresolved), held
    current, final Tmax, and Tmax slopes over the last two settle windows."""
    rows = []
    for episode_id, g in df.sort_values("step").groupby("episode_id", sort=True):
        t, tmax, cur = g["t_s"].to_numpy(), g["Tmax_K"].to_numpy(), g["I_A"].to_numpy()
        t_end = t[-1]
        last = t >= t_end - settle_window_s
        prev = (t >= t_end - 2 * settle_window_s) & ~last
        both = last | prev
        slope_last, slope_prev = _slope(t[last], tmax[last]), _slope(t[prev], tmax[prev])
        held = (t_end - t[0] >= 2 * settle_window_s
                and np.ptp(cur[both]) <= HOLD_CURRENT_RTOL * abs(cur[-1]))
        settling = slope_last < slope_prev or abs(slope_last) <= SETTLE_FLAT_K_S
        if g["runaway"].iloc[0]:
            outcome = "runaway"
        elif held and slope_last <= settle_eps_K_s and settling:
            outcome = "stable"
        else:
            outcome = "unresolved"
        rows.append(dict(episode_id=int(episode_id), label=g["label"].iloc[0],
                         ratio=float(g["ratio"].iloc[0]), outcome=outcome,
                         I_hold_A=float(cur[-1]), t_end_s=float(t_end),
                         Tmax_final_K=float(tmax[-1]), slope_last_K_s=slope_last,
                         slope_prev_K_s=slope_prev))
    return pd.DataFrame(rows)


def estimate_istar(runs: pd.DataFrame, bracket: tuple[float, float] | None = None) -> IStarEstimate:
    """Bracket the steady-state I* between the highest stable run and the
    lowest runaway run above it (target ratios; Ic from the stable runs).
    bracket=(ratio_lo, ratio_hi) overrides the data-derived bracket."""
    stable = runs[runs["outcome"] == "stable"]
    runaway = runs[runs["outcome"] == "runaway"]
    unresolved = runs[runs["outcome"] == "unresolved"]
    if stable.empty or (runaway.empty and bracket is None):
        raise ValueError(f"need both stable and runaway runs to bracket I* "
                         f"(stable={len(stable)}, runaway={len(runaway)}, "
                         f"unresolved={len(unresolved)}); check settle_eps_K_s / "
                         f"settle_window_s against the hold length")
    if bracket is not None:
        ratio_lo, ratio_hi = map(float, bracket)
        if not ratio_lo < ratio_hi:
            raise ValueError(f"bracket must satisfy lo < hi, got {bracket}")
    else:
        ratio_lo = float(stable["ratio"].max())
        above = runaway[runaway["ratio"] > ratio_lo]
        if above.empty:
            raise ValueError(f"no runaway run above the highest stable ratio {ratio_lo}")
        ratio_hi = float(above["ratio"].min())
    below = stable[stable["ratio"] <= ratio_lo]
    if below.empty:
        raise ValueError(f"no stable run at or below ratio_lo={ratio_lo} to set T*_lb")
    ic_A = float(np.median(stable["I_hold_A"] / stable["ratio"]))
    istar_ratio = 0.5 * (ratio_lo + ratio_hi)
    return IStarEstimate(
        ratio_lo=ratio_lo, ratio_hi=ratio_hi, istar_ratio=istar_ratio, ic_A=ic_A,
        istar_A=istar_ratio * ic_A, half_width_A=0.5 * (ratio_hi - ratio_lo) * ic_A,
        tstar_lb_K=float(below["Tmax_final_K"].max()),
        n_runaway=len(runaway), n_stable=len(stable), n_unresolved=len(unresolved),
        n_inversions=int((runaway["ratio"] <= ratio_lo).sum()),
        n_stable_above=int((stable["ratio"] >= ratio_hi).sum()),
        n_unresolved_outside=int(((unresolved["ratio"] < ratio_lo)
                                  | (unresolved["ratio"] > ratio_hi)).sum()),
        overridden=bracket is not None,
    )


def add_margin_labels(df: pd.DataFrame, est: IStarEstimate) -> pd.DataFrame:
    """
    Adds per-step columns:
        margin_safe       (I*_mid - I)/I*_mid, for reporting
        margin_lo         (I_lo - I)/I_lo where two-sided, else -inf
        margin_hi         (I_hi - I)/I_hi (always valid)
        margin_two_sided  Tmax_K <= T*_lb
        breach            margin_safe < 0
        breach_known      sign fixed by the interval (see module docstring)
    """
    cur = df["I_A"].to_numpy()
    two_sided = df["Tmax_K"].to_numpy() <= est.tstar_lb_K
    lo = np.where(two_sided, (est.istar_lo_A - cur) / est.istar_lo_A, -np.inf)
    hi = (est.istar_hi_A - cur) / est.istar_hi_A
    margin = (est.istar_A - cur) / est.istar_A
    # 1e-9 absorbs float noise in ratio * Ic at the bracket-defining runs.
    known_safe = lo >= -1e-9
    known_breach = hi <= 1e-9
    return df.assign(
        margin_safe=margin,
        margin_lo=lo,
        margin_hi=hi,
        margin_two_sided=two_sided,
        breach=(~known_safe & (known_breach | (margin < 0))).astype(int),
        breach_known=(known_safe | known_breach) & ~(known_safe & known_breach),
    )


def load_margin_sweep(path: str | Path = HOLD_PATH, dt_s: float = HOLD_DT_S,
                      threshold_K: float = T_RUNAWAY_K,
                      settle_window_s: float = SETTLE_WINDOW_S,
                      settle_eps_K_s: float = SETTLE_EPS_K_S,
                      bracket: tuple[float, float] | None = None,
                      est: IStarEstimate | None = None):
    """Returns (df, runs, est): the load_runaway_sweep long table with margin
    labels and each episode's outcome; the per-run classification; the I*
    estimate. Pass est (e.g. IStarEstimate.from_dict(meta["istar"])) to label
    a sweep that can't bracket I* itself -- the ramp-rate sweep has no stable
    runs -- with the I*, Ic and T*_lb of the sweep the model was trained on."""
    df = load_runaway_sweep(path, dt_s=dt_s, threshold_K=threshold_K)
    runs = classify_runs(df, settle_window_s, settle_eps_K_s)
    if est is None:
        est = estimate_istar(runs, bracket=bracket)
    elif bracket is not None:
        raise ValueError("pass either bracket or est, not both")
    df = add_margin_labels(df, est).merge(runs[["episode_id", "outcome"]], on="episode_id")
    return df, runs, est
