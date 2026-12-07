"""
train_fem_margin.py

Train GRU / Transformer / S4D models on the long-hold FEA sweep to predict,
at every step, the margin to the safe current I_safe(T) and the probability
that the tape is already past it (see hts_tape_env/fem_margin_data.py and
margin_seq.py). I* is bracketed from the sweep's stable/runaway split and
written to <out-dir>/fem_margin{tag}_istar.json alongside the per-run
classification CSV.

Usage
-----
    # check the run classification and I* bracket first, no training:
    python scripts/train_fem_margin.py --labels-only
    python scripts/train_fem_margin.py --archs gru --epochs 50
    python scripts/train_fem_margin.py --features voltage_asinh T_surface_K --tag _no_current
    python scripts/train_fem_margin.py --archs gru --crop-prob 0.5 --tag _crop
"""

import _bootstrap  # noqa: F401  (first import: caps BLAS threads, fixes sys.path)

import argparse
import json
from pathlib import Path

from hts_tape_env.fem_margin_data import (
    HOLD_DT_S,
    HOLD_PATH,
    SETTLE_EPS_K_S,
    SETTLE_WINDOW_S,
    load_margin_sweep,
)
from hts_tape_env.fem_runaway_data import T_RUNAWAY_K
from hts_tape_env.margin_seq import evaluate_margin_model, train_margin_model
from hts_tape_env.runaway_seq import ARCHS, DEFAULT_FEATURES, add_model_features, split_by_ratio_blocks


def _ratios(runs, outcome):
    r = runs.loc[runs["outcome"] == outcome, "ratio"]
    return "none" if r.empty else f"{len(r)} runs, I/Ic {r.min():.3f}-{r.max():.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", default=str(HOLD_PATH))
    ap.add_argument("--dt", type=float, default=HOLD_DT_S, help="resampling grid step [s]")
    ap.add_argument("--threshold-k", type=float, default=T_RUNAWAY_K, help="runaway onset Tmax [K]")
    ap.add_argument("--settle-window", type=float, default=SETTLE_WINDOW_S,
                    help="window for the final Tmax slope [s]")
    ap.add_argument("--settle-eps", type=float, default=SETTLE_EPS_K_S,
                    help="max final Tmax slope for a stable run [K/s]")
    ap.add_argument("--istar-bracket", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                    help="override the I* bracket [I/Ic], e.g. from restart runs not in --path")
    ap.add_argument("--labels-only", action="store_true",
                    help="classify runs, bracket I*, write the CSV/JSON, and stop")
    ap.add_argument("--archs", nargs="+", choices=ARCHS, default=list(ARCHS))
    ap.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    ap.add_argument("--block-width", type=float, default=0.02, help="I/Ic width of split blocks")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-prob", type=float, default=0.0,
                    help="probability a training episode starts at a random later step")
    ap.add_argument("--crop-max-s", type=float, default=10.0,
                    help="latest crop start [s] into the episode")
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--tag", default="", help="suffix for output filenames")
    args = ap.parse_args()

    df, runs, est = load_margin_sweep(args.path, dt_s=args.dt, threshold_K=args.threshold_k,
                                      settle_window_s=args.settle_window,
                                      settle_eps_K_s=args.settle_eps,
                                      bracket=args.istar_bracket)
    df = add_model_features(df)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / f"fem_margin{args.tag}_runs.csv", index=False)
    (out_dir / f"fem_margin{args.tag}_istar.json").write_text(json.dumps(est.to_dict(), indent=2))

    print(f"runaway    {_ratios(runs, 'runaway')}")
    print(f"stable     {_ratios(runs, 'stable')}")
    print(f"unresolved {_ratios(runs, 'unresolved')}")
    src = "override" if est.overridden else "from data"
    print(f"I* bracket I/Ic [{est.ratio_lo:.3f}, {est.ratio_hi:.3f}] ({src}) -> "
          f"I* in [{est.istar_lo_A:.2f}, {est.istar_hi_A:.2f}] A (Ic = {est.ic_A:.2f} A); "
          f"T*_lb = {est.tstar_lb_K:.3f} K")
    if est.n_inversions or est.n_stable_above or est.n_unresolved_outside:
        print(f"WARNING: {est.n_inversions} runaway run(s) at/below the bracket, "
              f"{est.n_stable_above} stable run(s) at/above it, "
              f"{est.n_unresolved_outside} unresolved run(s) outside it -- "
              f"inspect {out_dir / f'fem_margin{args.tag}_runs.csv'}")
    print(f"steps: {len(df)}, two-sided margin {df['margin_two_sided'].mean():.1%}, "
          f"breach known {df['breach_known'].mean():.1%}, "
          f"known breach {(df['breach'] * df['breach_known']).mean():.1%}\n")
    if args.labels_only:
        return

    splits = split_by_ratio_blocks(df, block_width=args.block_width)
    for name, part in splits.items():
        ep = part.groupby("episode_id").first()
        counts = ep["outcome"].value_counts().to_dict()
        print(f"{name:<5} {len(ep):4d} runs {counts}, I/Ic {ep['ratio'].min():.3f}-{ep['ratio'].max():.3f}")
    print(f"features: {args.features}\n")

    all_metrics = {}
    for arch in args.archs:
        print(f"=== {arch} ===")
        result = train_margin_model(
            splits["train"], splits["val"], arch=arch, feature_cols=args.features,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            patience=args.patience, seed=args.seed, crop_prob=args.crop_prob,
            crop_max_s=args.crop_max_s)
        test = evaluate_margin_model(result, splits["test"])
        result.meta.update(dt_s=args.dt, threshold_K=args.threshold_k, data_path=args.path,
                           block_width=args.block_width, istar=est.to_dict())
        ckpt = result.save(out_dir / f"fem_margin_{arch}{args.tag}.pt")
        test["per_episode"].to_csv(out_dir / f"fem_margin_{arch}{args.tag}_test_episodes.csv", index=False)
        all_metrics[arch] = {"val": result.metrics, "test": test["metrics"],
                             "stopped_epoch": result.meta["stopped_epoch"]}
        metrics_path = out_dir / f"fem_margin_{arch}{args.tag}_metrics.json"
        metrics_path.write_text(json.dumps({"args": vars(args), "istar": est.to_dict(),
                                            **all_metrics[arch]}, indent=2))
        print(f"saved {ckpt}, {metrics_path}\n")

    metric_names = list(next(iter(all_metrics.values()))["test"])
    print(f"{'test metric':<32}" + "".join(f"{a:>13}" for a in all_metrics))
    for m in metric_names:
        print(f"{m:<32}" + "".join(f"{all_metrics[a]['test'][m]:>13.4g}" for a in all_metrics))


if __name__ == "__main__":
    main()
