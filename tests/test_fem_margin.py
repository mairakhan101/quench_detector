"""
test_fem_margin.py -- margin-to-I*(T) labels from a long-hold FEA sweep and
the sequence models trained on them. Synthetic HDF5 only: the real hold
sweep (runs_hold60/sweep.h5) is checked with
`scripts/train_fem_margin.py --labels-only` when it lands.
"""

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from hts_tape_env.fem_data import RTD_CHANNELS
from hts_tape_env.fem_margin_data import (
    IStarEstimate,
    add_margin_labels,
    classify_runs,
    estimate_istar,
    load_margin_sweep,
)
from hts_tape_env.fem_runaway_data import load_runaway_sweep
from hts_tape_env.margin_seq import evaluate_margin_model, margin_loss, train_margin_model
from hts_tape_env.runaway_seq import add_model_features

IC = 300.0
T = 10.0 + np.linspace(0.0, 15.0, 61)   # 15 s at 0.25 s solver steps
DT = 0.05


def _tmax(kind):
    s = T - T[0]
    if kind == "flat":
        return np.full_like(s, 77.0)                     # zero slope: stable, not "unresolved"
    if kind.startswith("stable"):
        amp = float(kind.split(":")[1])
        return 77.0 + amp * (1 - np.exp(-s / 1.0))       # settles, decelerating
    if kind == "unresolved":
        return 77.0 + 0.01 * s                           # 10 mK/s, not decelerating
    tau = float(kind.split(":")[1])
    return 77.0 + 0.02 * np.exp(s / tau)                 # crosses 90 K mid-hold


RUNS = {  # ratio -> Tmax kind
    0.8: "flat",
    0.9: "stable:0.5",
    1.0: "stable:1.0",
    1.1: "unresolved",
    1.2: "runaway:1.5",
    1.3: "runaway:1.0",
}


def _write(path, runs):
    with h5py.File(path, "w") as f:
        for ratio, kind in runs.items():
            g = f.create_group(f"hold30_r{ratio}".replace(".", "p"))
            g.attrs["ratio"] = ratio
            g.attrs["status"] = "x"
            d = g.create_group("diagnostics")
            tmax = _tmax(kind)
            d["t"] = T
            d["Tmax"] = tmax
            d["I0"] = np.full_like(T, ratio * IC)
            d["V_CL_plus"] = np.zeros_like(T)
            d["V_CL_minus"] = 1e-4 * (tmax - 77.0)
            for c in RTD_CHANNELS:
                d[c] = tmax - 0.5
    return path


@pytest.fixture
def sweep_path(tmp_path):
    return _write(tmp_path / "sweep.h5", RUNS)


@pytest.fixture
def loaded(sweep_path):
    return load_margin_sweep(sweep_path, dt_s=DT)


def test_classify_runs(loaded):
    _, runs, _ = loaded
    assert dict(zip(runs["ratio"], runs["outcome"])) == {
        0.8: "stable", 0.9: "stable", 1.0: "stable", 1.1: "unresolved", 1.2: "runaway", 1.3: "runaway"}


def test_istar_bracket(loaded):
    _, _, est = loaded
    assert (est.ratio_lo, est.ratio_hi) == (1.0, 1.2)
    assert est.ic_A == pytest.approx(IC)
    assert est.istar_A == pytest.approx(1.1 * IC)
    assert est.half_width_A == pytest.approx(0.1 * IC)
    assert est.tstar_lb_K == pytest.approx(_tmax("stable:1.0")[-1], abs=1e-3)
    assert (est.n_stable, est.n_runaway, est.n_unresolved) == (3, 2, 1)
    assert est.n_inversions == est.n_stable_above == est.n_unresolved_outside == 0
    assert (est.istar_lo_A, est.istar_hi_A) == pytest.approx((1.0 * IC, 1.2 * IC))


def test_bracket_override(loaded, sweep_path):
    _, runs, _ = loaded
    est = estimate_istar(runs, bracket=(1.05, 1.15))
    assert est.overridden and est.istar_A == pytest.approx(1.1 * IC)
    assert est.n_unresolved_outside == 0                 # the 1.1 run is inside the bracket
    df, _, est2 = load_margin_sweep(sweep_path, dt_s=DT, bracket=(1.05, 1.15))
    run = df[df["ratio"] == 1.0]
    np.testing.assert_allclose(run["margin_lo"], (1.05 * IC - 1.0 * IC) / (1.05 * IC))


def test_margin_labels(loaded):
    df, _, est = loaded
    by = {r: g.sort_values("step") for r, g in df.groupby("ratio")}
    np.testing.assert_allclose(by[0.9]["margin_safe"], (est.istar_A - 0.9 * IC) / est.istar_A)
    np.testing.assert_allclose(by[0.9]["margin_lo"], (1.0 - 0.9) / 1.0)
    np.testing.assert_allclose(by[0.9]["margin_hi"], (1.2 - 0.9) / 1.2)
    # Stable runs stay at or below T*_lb -> two-sided labels, known safe
    # (the bracket-defining 1.0 run sits on margin_lo = 0).
    assert by[0.9]["margin_two_sided"].all() and by[1.0]["margin_two_sided"].all()
    assert by[1.0]["breach_known"].all() and (by[1.0]["breach"] == 0).all()
    # Runaway: two-sided until Tmax passes T*_lb, then upper bound only;
    # breach is known throughout since I >= I_hi.
    run = by[1.2]
    assert run["margin_two_sided"].iloc[0] and not run["margin_two_sided"].iloc[-1]
    assert np.array_equal(run["margin_two_sided"], run["Tmax_K"] <= est.tstar_lb_K)
    assert np.isneginf(run["margin_lo"].iloc[-1])
    assert (run["breach"] == 1).all() and run["breach_known"].all()
    # Inside the bracket the sign is unresolved.
    assert not by[1.1]["breach_known"].any()


def test_hot_state_below_istar_is_bound_and_masked():
    # A state below I* but hotter than T*_lb: margin is only an upper bound,
    # and since it's positive the breach sign is unknown.
    df = pd.DataFrame(dict(I_A=[300.0], Tmax_K=[85.0]))
    est = IStarEstimate(ratio_lo=1.0, ratio_hi=1.2, istar_ratio=1.1, ic_A=IC, istar_A=330.0,
                        half_width_A=30.0, tstar_lb_K=78.0, n_runaway=1, n_stable=1,
                        n_unresolved=0, n_inversions=0, n_stable_above=0,
                        n_unresolved_outside=0)
    row = add_margin_labels(df, est).iloc[0]
    assert row["margin_hi"] > 0 and np.isneginf(row["margin_lo"]) and not row["margin_two_sided"]
    assert not row["breach_known"]


def test_no_stable_runs_raises(tmp_path):
    path = _write(tmp_path / "s.h5", {1.1: "unresolved", 1.2: "runaway:1.5"})
    runs = classify_runs(load_runaway_sweep(path, dt_s=DT))
    with pytest.raises(ValueError, match="stable=0"):
        estimate_istar(runs)


def test_margin_loss_is_zero_inside_interval():
    # Step 0: two-sided [0.05, 0.15]; step 1: upper bound only (<= -0.1).
    batch = dict(mask=torch.ones(1, 2, dtype=torch.bool),
                 margin_lo=torch.tensor([[0.05, -float("inf")]]),
                 margin_hi=torch.tensor([[0.15, -0.1]]),
                 breach=torch.tensor([[0.0, 1.0]]), breach_known=torch.zeros(1, 2))
    logit = torch.zeros(1, 2)

    def loss(m0, m1):
        pred = torch.tensor([[m0, m1]], requires_grad=True)
        val = margin_loss({"margin": pred, "breach_logit": logit}, batch)
        val.backward()
        assert torch.isfinite(pred.grad).all()
        return val.item()

    assert loss(0.06, -0.5) == pytest.approx(0.0)
    assert loss(0.14, -0.1) == pytest.approx(0.0)
    assert loss(0.0, -0.5) > 0       # below the lower bound
    assert loss(0.1, 0.0) > 0        # above the upper bound


def test_train_and_evaluate_smoke(loaded):
    df = add_model_features(loaded[0])
    result = train_margin_model(df, df, arch="gru", epochs=2, patience=0, verbose=False,
                                model_kwargs={"hidden": 16})
    ev = evaluate_margin_model(result, df)
    m = ev["metrics"]
    assert (m["n_runaway_episodes"], m["n_stable_episodes"], m["n_unresolved_episodes"]) == (2, 3, 1)
    assert np.isfinite(m["margin_mean_miss"]) and np.isfinite(m["breach_auroc"])
    assert set(ev["per_episode"]["outcome"]) == {"runaway", "stable", "unresolved"}
