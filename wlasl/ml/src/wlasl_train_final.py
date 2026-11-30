"""
Step 8: train the FINAL model on train + val together and save it.

    python wlasl_train_final.py                  # transformer, 60 epochs -> final_model/final.pt

Same recipe as the comparison runs (same epochs, same cosine learning-rate schedule), but with
170 more clips to learn from. There is no validation set left to pick an epoch, so the model of
the LAST epoch is saved; the cosine schedule ends at a tiny learning rate, which is why the last
epoch is close to the best one. The test set is not used.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from wlasl_dataset import AugConfig, make_final_loader
from wlasl_evaluate import gloss_names
from wlasl_models import DEFAULT_LAYERS, build_model, count_params
from wlasl_preprocessing import preprocess_config
from wlasl_train import run_epoch, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--out", default="final_model")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--name", default="WLASL", help="dataset name stored in the model file, e.g. WLASL100"
    )
    args = ap.parse_args()
    if args.layers is None:
        args.layers = DEFAULT_LAYERS.get(args.model, 1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader, n_classes = make_final_loader(
        args.processed, args.batch_size, aug=AugConfig(), seed=args.seed
    )
    ds = loader.dataset
    cfg = {
        "n_features": ds.X.shape[2],
        "n_classes": n_classes,
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
    }
    model = build_model(args.model, **cfg).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    print(f"final model: {args.model} | parameters: {count_params(model):,} | device: {device}")
    print(f"training clips (train + val): {len(ds)} | classes {n_classes} | epochs {args.epochs}")

    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss, acc, _ = run_epoch(model, loader, loss_fn, device, opt)
        sched.step()
        history.append(
            {"epoch": epoch, "train_loss": loss, "train_acc": acc, "lr": opt.param_groups[0]["lr"]}
        )
        print(
            f"epoch {epoch:3d}/{args.epochs} | train loss {loss:.3f} acc {acc:.3f} | {time.time() - t0:.1f}s",
            flush=True,
        )

    pre_file = Path(args.processed) / "config.json"
    pre = json.loads(pre_file.read_text()) if pre_file.exists() else preprocess_config(ds.max_len)
    torch.save(
        {
            "model": args.model,
            "config": cfg,
            "state_dict": model.state_dict(),
            "epoch": args.epochs,
            "max_len": ds.max_len,
            "label_names": gloss_names(args.processed),
            "trained_on": "train+val",
            "n_clips": len(ds),
            "dataset": args.name,
            "preprocess": pre,
        },
        out / "final.pt",
    )
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"\nsaved: {out / 'final.pt'}")


if __name__ == "__main__":
    main()
