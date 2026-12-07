"""
eval_fem_margin_ramps.py

Ramp-rate test for the margin models (scripts/train_fem_margin.py), which were
trained on 20 A/s ramps only. Every ramped run starts at Ic and the alarm fires
at the same point of the ramp, so on that data "current reached ~1.03 Ic" and
"~0.34 s since the ramp started" can't be told apart. Varying the ramp rate
separates them:

    reads the physics  ->  alarm current I_alarm is the same at every ramp rate
    times the ramp     ->  alarm time is the same, so I_alarm = I_start + r * t_alarm(20 A/s)

The new sweep is evaluated without retraining. It has no stable runs, so it is
labeled with the I*, Ic and T*_lb stored in the checkpoint (the 60 s sweep's).
By default the same ratios at 20 A/s are added from the checkpoint's training
sweep as the baseline; pick ratios from the test-fold blocks so they're unseen
there (a warning lists any that aren't).

Outputs: <models-dir>/fem_margin_{arch}{tag}_ramps_episodes.csv per model,
a per-ramp-rate summary on stdout, and <plot-dir>/fem_margin_ramps.png.

Usage
-----
    python scripts/eval_fem_margin_ramps.py --path ~/Downloads/local-FreeFEM/3D-slit/electrothermal/runs_ramps/sweep.h5
    # models trained on the 0.5*Ic-start sweep; take the baseline from the Ic-start 60 s sweep:
    python scripts/eval_fem_margin_ramps.py --path .../runs_vary_ramp/sweep.h5 --suffix _ramp05 \\
        --baseline-path ~/Downloads/local-FreeFEM/3D-slit/electrothermal/runs_hold60/sweep.h5
"""

import _bootstrap  # noqa: F401  (first import: caps BLAS threads, fixes sys.path)

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
from plot_fem_margin import BAND, VARIANTS, _marker
from plot_fem_runaway import INK2, MUTED, _header, _style

from hts_tape_env.fem_margin_data import IStarEstimate, load_margin_sweep
from hts_tape_env.margin_seq import evaluate_margin_model, load_margin_model
from hts_tape_env.runaway_seq import add_model_features, split_by_ratio_blocks

BASELINE_RATE = 20.0


def load_data(path: str, meta: dict, est: IStarEstimate, baseline_path: str | None) -> pd.DataFrame:
    kw = dict(dt_s=meta["dt_s"], threshold_K=meta["threshold_K"], est=est)
    new, _, _ = load_margin_sweep(path, **kw)
    if new["ramp_rate_A_s"].isna().any():
        raise SystemExit(f"{path}: some runs have no ramp_rate in their status.json inputs")
    if baseline_path is None:
        return new
    ref, _, _ = load_margin_sweep(baseline_path, **kw)
    ratios = np.round(new["ratio"].unique(), 4)
    # Test fold = blocks of I/Ic, so it is the same set of ratios in any sweep on the same grid.
    test_ratios = set(np.round(split_by_ratio_blocks(ref, block_width=meta["block_width"])
                               ["test"]["ratio"].unique(), 4))
    seen = sorted(r for r in ratios if r not in test_ratios)
    if seen:
        print(f"WARNING: ratios {seen} are outside the test-fold blocks; "
              f"their 20 A/s baseline isn't held out")
    missing = sorted(set(ratios) - set(np.round(ref["ratio"].unique(), 4)))
    if missing:
        print(f"WARNING: no 20 A/s baseline in {baseline_path} for ratios {missing}")
    ref = ref[np.round(ref["ratio"], 4).isin(ratios)].copy()
    ref["episode_id"] += new["episode_id"].max() + 1
    return pd.concat([new, ref], ignore_index=True)


def summarize(pe: pd.DataFrame, ic_A: float) -> pd.DataFrame:
    run = pe[pe["outcome"] == "runaway"]
    g = run.groupby("ramp_rate_A_s")
    return pd.DataFrame({
        "n_runaway": g.size(),
        "detected": g["t_alarm_s"].apply(lambda s: s.notna().mean()),
        "alarm_I/Ic": g["alarm_I_A"].median() / ic_A,
        "alarm_I/Ic_p10": g["alarm_I_A"].quantile(0.1) / ic_A,
        "alarm_I/Ic_p90": g["alarm_I_A"].quantile(0.9) / ic_A,
        "alarm_t_s": g["t_alarm_s"].median(),
        "warning_s": g["warning_s"].median(),
        "outside_frac": g["outside_frac"].mean(),
        "n_not_runaway": pe[pe["outcome"] != "runaway"].groupby("ramp_rate_A_s").size(),
    }).fillna({"n_not_runaway": 0})


def hypotheses(pe: pd.DataFrame, start_I_A: float, ic_A: float, rates):
    """Alarm current [I/Ic] each hypothesis predicts at `rates`, anchored on the
    20 A/s runs; None if there are no 20 A/s runaway runs."""
    base = pe[(pe["outcome"] == "runaway") & np.isclose(pe["ramp_rate_A_s"], BASELINE_RATE)]
    if base["t_alarm_s"].notna().sum() == 0:
        return None
    t20, i20 = base["t_alarm_s"].median(), base["alarm_I_A"].median()
    rates = np.asarray(rates, dtype=float)
    return {"physics": np.full_like(rates, i20 / ic_A),
            "timing": (start_I_A + rates * t20) / ic_A}


def plot(pes: dict, start_I_A: float, est: IStarEstimate, out: Path):
    rates = sorted(set().union(*(pe["ramp_rate_A_s"].unique() for pe in pes.values())))
    fig, (ax_i, ax_w) = plt.subplots(1, 2, figsize=(13.33, 5.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.72, bottom=0.14, wspace=0.22)
    offsets = {tag: f for tag, f in zip(pes, (0.96, 1.04))}   # side by side on the log axis
    for tag, pe in pes.items():
        run = pe[pe["outcome"] == "runaway"]
        x = run["ramp_rate_A_s"] * offsets[tag]
        ax_i.plot(x, run["alarm_I_A"] / est.ic_A, **_marker(tag))
        ax_w.plot(x, run["warning_s"], **_marker(tag))
        med = run.groupby("ramp_rate_A_s")["alarm_I_A"].median() / est.ic_A
        ax_i.plot(med.index * offsets[tag], med.values, color=VARIANTS[tag][1], lw=1.5, alpha=0.6)

    ax_i.axhspan(est.ratio_lo, est.ratio_hi, color=BAND, lw=0, zorder=0)
    hyp = hypotheses(next(iter(pes.values())), start_I_A, est.ic_A, np.geomspace(min(rates), max(rates), 50))
    if hyp is not None:
        xs = np.geomspace(min(rates), max(rates), 50)
        ax_i.plot(xs, hyp["physics"], color=MUTED, lw=1.2, ls=(0, (1, 2)))
        ax_i.plot(xs, hyp["timing"], color=MUTED, lw=1.2, ls=(0, (5, 3)))
        ax_i.text(xs[-1], hyp["physics"][-1], "reads current ", color=INK2, fontsize=10.5,
                  ha="right", va="bottom")
        ax_i.text(xs[-1], hyp["timing"][-1], "times the ramp ", color=INK2, fontsize=10.5,
                  ha="right", va="top")
    for ax, title, ylabel in [(ax_i, "Transport current at the alarm", "I/Ic at first P(past I_safe) >= 0.5"),
                              (ax_w, "Warning before 90 K", "seconds")]:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(rates))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("ramp rate (A/s)")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    ax_w.set_yscale("log")
    ax_w.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    ax_w.yaxis.set_major_formatter(ScalarFormatter())
    ax_w.yaxis.set_minor_locator(NullLocator())
    _header(fig, "Does the alarm follow the current or the clock?",
            f"Runaway runs; models trained on {BASELINE_RATE:g} A/s only. Gray: I* bracket "
            f"[{est.ratio_lo:.3f}, {est.ratio_hi:.3f}] Ic. Lines: medians; references anchored on the "
            f"{BASELINE_RATE:g} A/s runs.")
    handles = [Line2D([], [], **_marker(t), label=VARIANTS[t][0]) for t in pes]
    handles += [Patch(color=BAND, label="I* bracket")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.985), ncol=len(handles),
               fontsize=12, columnspacing=1.4)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", required=True, help="ramp-rate sweep HDF5")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--arch", default="gru")
    ap.add_argument("--suffix", default="", help="checkpoint suffix after the variant tag, e.g. _crop")
    ap.add_argument("--no-baseline", action="store_true",
                    help="don't add the same ratios at 20 A/s from the training sweep")
    ap.add_argument("--baseline-path", default=None,
                    help="sweep for the 20 A/s baseline (default: the checkpoint's training sweep). "
                         "Its ramps should start where --path's do, or the timing reference is off")
    ap.add_argument("--plot-dir", default="plots/fem_margin")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    name = lambda tag: f"fem_margin_{args.arch}{tag}{args.suffix}"  # noqa: E731
    results = {tag: load_margin_model(models_dir / f"{name(tag)}.pt")
               for tag in VARIANTS if (models_dir / f"{name(tag)}.pt").exists()}
    if not results:
        raise SystemExit(f"no {name('')}*.pt / {name('_no_current')}.pt checkpoints in {models_dir}")
    meta = next(iter(results.values())).meta
    est = IStarEstimate.from_dict(meta["istar"])
    baseline_path = None if args.no_baseline else (args.baseline_path or meta["data_path"])
    df = add_model_features(load_data(args.path, meta, est, baseline_path))
    ramped = df[df["step"] == 0]
    start_I_A = float(ramped.loc[ramped["I_A"] >= est.ic_A * 0.999, "I_A"].median())
    print(f"I* bracket [{est.ratio_lo:.3f}, {est.ratio_hi:.3f}] Ic, Ic = {est.ic_A:.2f} A "
          f"(from {meta['data_path']}); ramps start at {start_I_A:.1f} A")
    print(f"episodes per ramp rate: {df.groupby('ramp_rate_A_s')['episode_id'].nunique().to_dict()}\n")

    pes = {}
    pd.set_option("display.width", 200)
    for tag, result in results.items():
        pe = evaluate_margin_model(result, df)["per_episode"]
        pe.to_csv(models_dir / f"{name(tag)}_ramps_episodes.csv", index=False)
        pes[tag] = pe
        table = summarize(pe, est.ic_A)
        hyp = hypotheses(pe, start_I_A, est.ic_A, table.index)
        if hyp is not None:
            table["if_physics"], table["if_timing"] = hyp["physics"], hyp["timing"]
        print(f"=== {VARIANTS[tag][0]} ===")
        print(table.to_string(float_format=lambda v: f"{v:.3f}"), "\n")

    _style()
    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    out = plot_dir / f"fem_margin_ramps{args.suffix}.png"
    plot(pes, start_I_A, est, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
