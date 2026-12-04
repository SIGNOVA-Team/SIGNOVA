"""
Step 7: compare the models fairly.  One training run on a 170-clip validation set is too noisy
(+/- 7 points), so every setting is trained with several seeds and we compare the averages.

    python wlasl_experiments.py                         # train every missing run, then print the table
    python wlasl_experiments.py --only gru,cnn          # only some settings
    python wlasl_experiments.py --seeds 0,1,2,3,4       # more seeds
    python wlasl_experiments.py --summary_only          # just rebuild the table from finished runs
    python wlasl_experiments.py --test --final --only cnn   # TEST set, once, after the choice is made

Runs are saved in runs/exp/<setting>_s<seed>/ (with log.txt); tables in results/.
Finished runs are skipped, so you can stop it and start it again.
"""

import argparse
import csv
import subprocess  # nosec B404
import sys
import time
from pathlib import Path

import numpy as np

CONFIGS = {
    "gru": ["--model", "gru"],
    "cnn": ["--model", "cnn"],
    "transformer": ["--model", "transformer"],
    "cnn_mirror": ["--model", "cnn", "--mirror_p", "0.5"],
    "cnn_noaug": ["--model", "cnn", "--no_aug"],
    "cnn_drop05": ["--model", "cnn", "--dropout", "0.5"],
    "transformer_h256": ["--model", "transformer", "--hidden", "256"],
    "transformer_drop02": ["--model", "transformer", "--dropout", "0.2"],
}


def best_row(run_dir):
    """The history row of the best validation epoch (the one saved in best.pt)."""
    with open(Path(run_dir) / "history.csv") as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return max(rows, key=lambda r: (r["val_acc"], -r["val_loss"]))


def run_all(names, seeds, root, processed, train_script):
    jobs = [(n, s) for n in names for s in seeds]
    for i, (n, s) in enumerate(jobs, 1):
        out = Path(root) / f"{n}_s{s}"
        if (out / "best.pt").exists() and (out / "history.csv").exists():
            print(f"[{i}/{len(jobs)}] {n} seed {s}: already done", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            train_script,
            *CONFIGS[n],
            "--seed",
            str(s),
            "--out",
            str(out),
            "--processed",
            processed,
        ]
        t0 = time.time()
        with open(out / "log.txt", "w") as log:
            code = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT).returncode  # nosec B603
        if code != 0:
            print(f"[{i}/{len(jobs)}] {n} seed {s}: FAILED, see {out / 'log.txt'}", flush=True)
            continue
        b = best_row(out)
        print(
            f"[{i}/{len(jobs)}] {n} seed {s}: val top-1 {b['val_acc']:.3f} "
            f"(best epoch {int(b['epoch'])}, {time.time() - t0:.0f}s)",
            flush=True,
        )


def collect_val(names, seeds, root):
    rows = []
    for n in names:
        for s in seeds:
            out = Path(root) / f"{n}_s{s}"
            if (out / "history.csv").exists():
                b = best_row(out)
                rows.append(
                    {
                        "setting": n,
                        "seed": s,
                        "best_epoch": int(b["epoch"]),
                        "top1": b["val_acc"],
                        "top5": b["val_top5"],
                        "train_acc": b["train_acc"],
                    }
                )
    return rows


def collect_test(names, seeds, root, processed):
    from wlasl_evaluate import evaluate

    rows = []
    for n in names:
        for s in seeds:
            out = Path(root) / f"{n}_s{s}"
            if (out / "best.pt").exists():
                r = evaluate(str(out), processed, "test")
                rows.append(
                    {
                        "setting": n,
                        "seed": s,
                        "best_epoch": r["epoch_of_checkpoint"],
                        "top1": r["top1"],
                        "top5": r["top5"],
                        "per_class": r["macro_acc"],
                    }
                )
    return rows


def summarize(rows):
    table = []
    for n in dict.fromkeys(r["setting"] for r in rows):
        v = np.array([r["top1"] for r in rows if r["setting"] == n])
        v5 = np.array([r["top5"] for r in rows if r["setting"] == n])
        table.append(
            {
                "setting": n,
                "runs": len(v),
                "top1_mean": v.mean(),
                "top1_std": v.std(ddof=1) if len(v) > 1 else 0.0,
                "top1_min": v.min(),
                "top1_max": v.max(),
                "top5_mean": v5.mean(),
            }
        )
    return sorted(table, key=lambda t: -t["top1_mean"])


def save_csv(rows, path):
    if rows:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows
            )


def show(table, title):
    print(f"\n{title}")
    print(
        f"{'setting':14s} {'runs':>4s} {'top-1 mean':>11s} {'std':>6s} {'min':>6s} {'max':>6s} {'top-5 mean':>11s}"
    )
    for t in table:
        print(
            f"{t['setting']:14s} {t['runs']:4d} {t['top1_mean']:11.3f} {t['top1_std']:6.3f} "
            f"{t['top1_min']:6.3f} {t['top1_max']:6.3f} {t['top5_mean']:11.3f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(CONFIGS), help="comma separated settings")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--root", default="runs/exp")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    ap.add_argument(
        "--train_script", default=str(Path(__file__).resolve().with_name("wlasl_train.py"))
    )
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument(
        "--test", action="store_true", help="evaluate the finished runs on the TEST set"
    )
    ap.add_argument("--final", action="store_true", help="required together with --test")
    args = ap.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()]
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown setting(s) {unknown}; choose from {list(CONFIGS)}")
    seeds = [int(s) for s in args.seeds.split(",")]

    if args.test:
        if not args.final:
            raise SystemExit(
                "The test set is only for the final comparison. Add --final when you are sure."
            )
        rows = collect_test(names, seeds, args.root, args.processed)
        save_csv(rows, Path(args.results) / "test_runs.csv")
        table = summarize(rows)
        save_csv(table, Path(args.results) / "test_summary.csv")
        show(table, "TEST set (mean over seeds)")
        print(f"\nsaved in {args.results}/test_runs.csv and test_summary.csv")
        return

    if not args.summary_only:
        run_all(names, seeds, args.root, args.processed, args.train_script)
    rows = collect_val(names, seeds, args.root)
    if not rows:
        raise SystemExit("no finished runs found")
    save_csv(rows, Path(args.results) / "val_runs.csv")
    table = summarize(rows)
    save_csv(table, Path(args.results) / "val_summary.csv")
    show(table, "VALIDATION set (mean over seeds; the val set has only 170 clips)")
    print(f"\nsaved in {args.results}/val_runs.csv and val_summary.csv")


if __name__ == "__main__":
    main()
