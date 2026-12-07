"""
plot_fem_margin.py

Slide figures for the margin-to-I*(T) models (scripts/train_fem_margin.py),
all on the held-out test runs, comparing the GRU with and without the current
input:

  fem_margin_trajectories.png  four example runs (stable, inside the I* bracket,
                               just above it, fast runaway): predicted margin vs
                               the label interval, and breach probability
  fem_margin_vs_current.png    per run vs I/Ic: % of steps outside the label
                               interval, alarm delay after I passes I_hi, and
                               warning time before 90 K
  fem_margin_metrics.png       headline test metrics side by side

Labels are rebuilt with the I* bracket stored in the checkpoint, so they match
what the models were trained on.

Usage
-----
    python scripts/plot_fem_margin.py
    python scripts/plot_fem_margin.py --models-dir models_gpu --arch gru --out-dir plots/fem_margin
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
from matplotlib.ticker import FixedLocator, ScalarFormatter
from plot_fem_runaway import AXIS, GRID, INK, INK2, MUTED, SURFACE, _header, _style

from hts_tape_env.fem_margin_data import load_margin_sweep
from hts_tape_env.margin_seq import evaluate_margin_model, load_margin_model, predict_episodes
from hts_tape_env.runaway_seq import add_model_features, split_by_ratio_blocks

# Reference categorical slots 1-2 (documented all-pairs CVD pass, light mode).
VARIANTS = {"": ("With current", "#2a78d6"), "_no_current": ("No current", "#eb6834")}
BAND = "#dcdad3"         # label interval: neutral, recessive
UNKNOWN = "#efeee9"      # breach label masked
EXAMPLE_TARGETS = [(0.90, "Stable"), (1.00, "Inside the I* bracket"),
                   (1.05, "Just above the bracket"), (1.30, "Fast runaway")]


def load(models_dir: Path, arch: str, path: str | None):
    results = {}
    for tag in VARIANTS:
        ckpt = models_dir / f"fem_margin_{arch}{tag}.pt"
        if ckpt.exists():
            results[tag] = load_margin_model(ckpt)
    if not results:
        raise SystemExit(f"no fem_margin_{arch}*.pt checkpoints in {models_dir}")
    meta = next(iter(results.values())).meta
    ist = meta["istar"]
    df, _, est = load_margin_sweep(path or meta["data_path"], dt_s=meta["dt_s"],
                                   threshold_K=meta["threshold_K"],
                                   bracket=(ist["ratio_lo"], ist["ratio_hi"]))
    test = split_by_ratio_blocks(add_model_features(df), block_width=meta["block_width"])["test"]
    preds = {tag: {e["episode_id"]: e for e in predict_episodes(r, test)} for tag, r in results.items()}
    evals = {tag: evaluate_margin_model(r, test) for tag, r in results.items()}
    return results, test, est, preds, evals


def _variant_legend(fig, extra=()):
    handles = [Line2D([], [], color=c, lw=2.5, label=n) for n, c in
               (VARIANTS[t] for t in VARIANTS)] + list(extra)
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.985),
               ncol=len(handles), fontsize=12, handlelength=1.8, columnspacing=1.4)


def fig_trajectories(preds, test, est, out: Path):
    tags = list(preds)
    eps = next(iter(preds.values()))
    ratios = test.groupby("episode_id")["ratio"].first()
    picks = [(int((ratios - r).abs().idxmin()), title) for r, title in EXAMPLE_TARGETS]

    fig, axes = plt.subplots(2, 4, figsize=(13.33, 6.4), sharey="row",
                             gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.07, right=0.99, top=0.74, bottom=0.10, hspace=0.32, wspace=0.08)
    for col, (eid, title) in enumerate(picks):
        e = eps[eid]
        t, lo, hi = e["t_s"], e["margin_lo"], e["margin_hi"]
        ax, axp = axes[0, col], axes[1, col]
        ax.set_title(f"{title}\n", loc="left")
        ax.text(0, 1.02, f"I/Ic = {e['ratio']:.3f}, {e['outcome']}", transform=ax.transAxes,
                fontsize=11, color=INK2, va="bottom")
        ax.fill_between(t, np.where(np.isfinite(lo), lo, -1.0), hi, color=BAND, lw=0, step="mid")
        ax.axhline(0, color=AXIS, lw=1)
        for tag in tags:
            ax.plot(t, preds[tag][eid]["margin_pred"], color=VARIANTS[tag][1], lw=2,
                    solid_capstyle="round")
            axp.plot(t, preds[tag][eid]["breach_prob"], color=VARIANTS[tag][1], lw=2,
                     solid_capstyle="round")
        unknown = e["breach_known"] == 0
        axp.fill_between(t, 0, 1, where=unknown, color=UNKNOWN, lw=0, step="mid")
        axp.axhline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)))
        for a in (ax, axp):
            a.grid(axis="y")
            a.set_axisbelow(True)
            a.set_xlim(t[0], t[-1])
        axp.set_xlabel("time since run start (s)")
    axes[0, 0].set_ylim(-0.35, 0.35)
    axes[1, 0].set_ylim(-0.03, 1.03)
    axes[0, 0].set_ylabel("margin to I_safe(T)")
    axes[1, 0].set_ylabel("P(past I_safe)")
    _header(fig, "Predicted margin vs. the label interval",
            f"Gray band: margin consistent with I* in [{est.ratio_lo:.3f}, {est.ratio_hi:.3f}] Ic; "
            f"open below once Tmax > T*_lb = {est.tstar_lb_K:.2f} K.  Light gray (bottom): breach label unknown.")
    _variant_legend(fig, [Patch(color=BAND, label="label interval")])
    fig.savefig(out, dpi=200)
    plt.close(fig)


def _marker(tag):
    # With current: open ring; no current: small filled dot that fits inside it.
    color = VARIANTS[tag][1]
    if tag == "":
        return dict(ls="none", marker="o", ms=9, mfc="none", mec=color, mew=1.6)
    return dict(ls="none", marker="o", ms=4.5, color=color, mec=color, mew=0)


def fig_vs_current(preds, evals, est, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 4.6), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.70, bottom=0.15, wspace=0.25)
    ax_out, ax_delay, ax_warn = axes
    for tag, eps in preds.items():
        color = VARIANTS[tag][1]
        mk = _marker(tag)
        rows = []
        for e in eps.values():
            miss = (np.maximum(e["margin_lo"] - e["margin_pred"], 0)
                    + np.maximum(e["margin_pred"] - e["margin_hi"], 0))
            rows.append((e["ratio"], 100 * np.mean(miss > 0)))
        r = pd.DataFrame(rows, columns=["ratio", "pct"]).sort_values("ratio")
        ax_out.plot(r["ratio"], r["pct"], **mk)
        pe = evals[tag]["per_episode"]
        run = pe[pe["outcome"] == "runaway"].sort_values("ratio")
        ax_delay.plot(run["ratio"], run["alarm_delay_s"], **mk)
        ax_warn.plot(run["ratio"], run["warning_s"], **mk)
    titles = [("Steps outside the label interval", "% of the run's steps"),
              ("Alarm time relative to I reaching I_hi", "seconds (negative = before)"),
              ("Warning before 90 K", "seconds")]
    for ax, (title, ylabel) in zip(axes, titles):
        ax.axvspan(est.ratio_lo, est.ratio_hi, color=BAND, lw=0, zorder=0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("transport current I/Ic")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    ax_delay.axhline(0, color=AXIS, lw=1)
    ax_warn.set_yscale("log")
    ax_warn.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
    ax_warn.yaxis.set_major_formatter(ScalarFormatter())
    ax_warn.yaxis.set_minor_locator(FixedLocator([]))
    _header(fig, "Per-run performance vs. transport current",
            f"Held-out test runs. Gray: the I* bracket [{est.ratio_lo:.3f}, {est.ratio_hi:.3f}] Ic. "
            "Alarm = first step with P(past I_safe) >= 0.5. Rings and dots coincide where the models agree.")
    handles = [Line2D([], [], **_marker(t), label=VARIANTS[t][0]) for t in VARIANTS]
    fig.legend(handles=handles + [Patch(color=BAND, label="I* bracket")], loc="upper right",
               bbox_to_anchor=(0.995, 0.985), ncol=3, fontsize=12, columnspacing=1.4)
    fig.savefig(out, dpi=200)
    plt.close(fig)


METRIC_PANELS = [
    ("margin_outside_interval_rate", 100, "{:.2f}%", "Outside label interval", "% of test steps"),
    ("margin_bound_violation_rate", 100, "{:.2f}%", "Above bound, Tmax > T*_lb", "% of those steps"),
    ("median_alarm_delay_s", 1, "{:+.2f} s", "Alarm vs. I reaching I_hi", "median, s (negative = before)"),
    ("median_warning_s", 1, "{:.1f} s", "Warning before 90 K", "median, seconds"),
]


def fig_metrics(evals, out: Path):
    tags = list(evals)
    fig, axes = plt.subplots(1, len(METRIC_PANELS), figsize=(13.33, 3.6), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.58, bottom=0.2, wspace=0.35)
    y = np.arange(len(tags))[::-1]
    for ax, (key, scale, fmt, title, xlabel) in zip(axes, METRIC_PANELS):
        vals = [evals[t]["metrics"][key] * scale for t in tags]
        lo, hi = min(0.0, *vals), max(0.0, *vals)
        pad = 0.45 * ((hi - lo) or 1.0)
        for yi, tag, v in zip(y, tags, vals):
            color = VARIANTS[tag][1]
            ax.plot([0, v], [yi, yi], color=GRID, lw=2, solid_capstyle="round", zorder=1)
            ax.plot(v, yi, "o", ms=11, color=color, mec=SURFACE, mew=2, zorder=3)
            ax.text(v, yi, ("   " + fmt.format(v)) if v >= 0 else (fmt.format(v) + "   "),
                    ha="left" if v >= 0 else "right", va="center", fontsize=11, color=INK)
        ax.set_xlim(lo - (pad if lo < 0 else 0), hi + (pad if hi > 0 else 0.05 * pad))
        if lo < 0:
            ax.axvline(0, color=AXIS, lw=1)
        ax.set_ylim(-0.6, len(tags) - 0.2)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [VARIANTS[t][0] for t in tags])
    m = evals[tags[0]]["metrics"]
    det = "; ".join(f"{VARIANTS[t][0]}: {evals[t]['metrics']['detection_rate']:.0%} detected, "
                    f"{evals[t]['metrics']['false_alarm_rate']:.0%} false alarms" for t in tags)
    _header(fig, "Headline test metrics",
            f"{m['n_runaway_episodes']} runaway / {m['n_stable_episodes']} stable / "
            f"{m['n_unresolved_episodes']} unresolved test runs, single seed each.\n{det}.")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--arch", default="gru")
    ap.add_argument("--path", default=None, help="sweep HDF5 (default: the path stored in the checkpoint)")
    ap.add_argument("--out-dir", default="plots/fem_margin")
    args = ap.parse_args()

    _style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, test, est, preds, evals = load(Path(args.models_dir), args.arch, args.path)
    fig_trajectories(preds, test, est, out_dir / "fem_margin_trajectories.png")
    fig_vs_current(preds, evals, est, out_dir / "fem_margin_vs_current.png")
    fig_metrics(evals, out_dir / "fem_margin_metrics.png")
    print(f"wrote 3 figures to {out_dir}")


if __name__ == "__main__":
    main()
