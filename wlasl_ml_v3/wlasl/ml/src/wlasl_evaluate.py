"""
Step 6: evaluate a trained run.

    python wlasl_evaluate.py --run runs/gru                 # validation set: metrics + curves.png
    python wlasl_evaluate.py --run runs/gru --split test --final     # TEST set, only for the final comparison
    python wlasl_evaluate.py --run final_model --ckpt final.pt --split test --final   # the final model

The test set picks no model and no setting. It is only looked at once the choice is made,
so the number we report is honest. That is why --final is required for it.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from wlasl_metrics import (
    accuracy_by_group,
    per_class_accuracy,
    top_confusions,
    topk_accuracy,
)


def predict(run_dir, processed, split, ckpt="best.pt"):
    """Run a checkpoint on a split. Returns (logits, labels, checkpoint, video_ids)."""
    import torch
    from wlasl_dataset import SignDataset
    from wlasl_models import build_model

    ck = torch.load(Path(run_dir) / ckpt, map_location="cpu", weights_only=True)
    model = build_model(ck["model"], **ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ds = SignDataset(split, processed, augment_data=False)
    out = []
    with torch.no_grad():
        for i in range(0, len(ds), 64):
            batch = [ds[j] for j in range(i, min(i + 64, len(ds)))]
            x = torch.stack([b[0] for b in batch])
            lengths = torch.stack([b[1] for b in batch])
            out.append(model(x, lengths).numpy())
    return np.concatenate(out), ds.labels, ck, ds.video_ids


def gloss_names(processed):
    """label -> word, collected from every split."""
    names = {}
    for s in ("train", "val", "test"):
        p = Path(processed) / f"{s}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            names.update(
                {
                    int(label): str(gloss)
                    for label, gloss in zip(d["labels"], d["glosses"], strict=True)
                }
            )
    return names


def plot_curves(run_dir):
    """loss and accuracy per epoch from history.csv -> curves.png. Returns the best-epoch row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(Path(run_dir) / "history.csv") as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    ep = [r["epoch"] for r in rows]
    best = max(rows, key=lambda r: (r["val_acc"], -r["val_loss"]))
    _fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ep, [r["train_loss"] for r in rows], label="train")
    ax[0].plot(ep, [r["val_loss"] for r in rows], label="val")
    ax[0].set_title("loss")
    ax[1].plot(ep, [r["train_acc"] for r in rows], label="train (with augmentation)")
    ax[1].plot(ep, [r["val_acc"] for r in rows], label="val")
    ax[1].set_title("accuracy")
    for a in ax:
        a.axvline(best["epoch"], color="gray", ls="--", lw=1)
        a.set_xlabel("epoch")
        a.legend()
    plt.tight_layout()
    plt.savefig(Path(run_dir) / "curves.png", dpi=120)
    plt.close()
    return best


def evaluate(run_dir, processed, split, ckpt="best.pt", meta=None):
    logits, y, ck, video_ids = predict(run_dir, processed, split, ckpt)
    pred = logits.argmax(1)
    names = gloss_names(processed)
    per = per_class_accuracy(y, pred)
    res = {
        "run": str(run_dir),
        "model": ck["model"],
        "split": split,
        "epoch_of_checkpoint": ck["epoch"],
        "clips": len(y),
        "classes_in_split": len(per),
        "top1": float((pred == y).mean()),
        "top5": topk_accuracy(logits, y, 5),
        "macro_acc": float(np.mean([a for a, _ in per.values()])),
    }
    ranked = sorted(per.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
    res["worst_classes"] = [(names.get(c, c), round(a, 2), n) for c, (a, n) in ranked[:10]]
    res["best_classes"] = [(names.get(c, c), round(a, 2), n) for c, (a, n) in ranked[::-1][:10]]
    res["top_confusions"] = [
        (names.get(t, t), names.get(p, p), n) for (t, p), n in top_confusions(y, pred, 10)
    ]
    if meta:  # accuracy per video source, needs the metadata csv (it has the 'source' column)
        import pandas as pd

        src = pd.read_csv(meta, dtype={"video_id": str}).set_index("video_id")["source"]
        groups = [src.get(str(v), "?") for v in video_ids]
        by = accuracy_by_group(groups, y, pred)
        res["by_source"] = sorted(
            ((g, n, round(a, 3)) for g, (n, a) in by.items()), key=lambda t: -t[1]
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder with best.pt, e.g. runs/gru")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument(
        "--ckpt",
        default="best.pt",
        help="checkpoint file inside --run (final.pt for the final model)",
    )
    ap.add_argument(
        "--meta",
        default=None,
        help="metadata csv (e.g. checked100/wlasl100_ok.csv): adds accuracy per video source",
    )
    ap.add_argument("--final", action="store_true", help="required to look at the test set")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit(
            "The test set is only for the final comparison. Add --final when you are sure."
        )

    res = evaluate(args.run, args.processed, args.split, args.ckpt, args.meta)
    print(
        f"{res['model']} on {res['split']}: {res['clips']} clips, {res['classes_in_split']} classes "
        f"(checkpoint from epoch {res['epoch_of_checkpoint']})"
    )
    print(f"  top-1 accuracy      {res['top1']:.3f}")
    print(f"  top-5 accuracy      {res['top5']:.3f}")
    print(f"  per-class average   {res['macro_acc']:.3f}   (every word counts the same)")
    # rough 95% interval of top-1 because the set is small
    se = (res["top1"] * (1 - res["top1"]) / res["clips"]) ** 0.5
    print(
        f"  top-1 uncertainty   about +/- {1.96 * se:.3f} (the set has only {res['clips']} clips)"
    )
    print("  hardest words (word, accuracy, clips):", res["worst_classes"])
    print("  easiest words:", res["best_classes"])
    print("  most common mistakes (true -> predicted, count):")
    for t, p, n in res["top_confusions"]:
        print(f"    {t} -> {p}: {n}")

    if "by_source" in res:
        print("  accuracy by video source (source, clips, top-1):")
        for g, n, a in res["by_source"]:
            print(f"    {g:15s} {n:4d}   {a:.3f}")

    if args.split == "val" and args.ckpt == "best.pt":
        best = plot_curves(args.run)
        print(
            f"\nbest epoch {int(best['epoch'])}: train accuracy {best['train_acc']:.3f} (with augmentation, "
            f"so it is lower than on clean data) vs val accuracy {best['val_acc']:.3f}"
        )
        print(f"curves saved: {Path(args.run) / 'curves.png'}")
    suffix = "" if args.ckpt == "best.pt" else "_" + Path(args.ckpt).stem
    out = Path(args.run) / f"eval_{args.split}{suffix}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
