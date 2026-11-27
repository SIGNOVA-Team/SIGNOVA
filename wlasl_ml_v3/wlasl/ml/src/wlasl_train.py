"""
Step 5: training loop.

    python wlasl_train.py --smoke      # 2 tiny epochs, only checks that everything runs
    python wlasl_train.py              # full run, saves runs/gru/best.pt + history.csv + config.json
    python wlasl_train.py --model cnn  # other models: cnn, transformer (saved in runs/<model>)

The model is picked by the best VALIDATION accuracy (early stopping). The test set is NOT used
here; it is evaluated once, at the end, in step 6.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from wlasl_dataset import AugConfig, make_loaders
from wlasl_models import DEFAULT_LAYERS, build_model, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None, max_batches=0):
    """One pass over `loader`. Trains if an optimizer is given, otherwise only evaluates.
    Returns (loss, top1 accuracy, top5 accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, n, top1, top5 = 0.0, 0, 0, 0
    with torch.set_grad_enabled(training):
        for b, (x, lengths, y) in enumerate(loader):
            if max_batches and b >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            logits = model(x, lengths)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            k = min(5, logits.size(1))
            best = logits.topk(k, dim=1).indices
            n += len(y)
            total_loss += loss.item() * len(y)
            top1 += (best[:, 0] == y).sum().item()
            top5 += (best == y[:, None]).any(dim=1).sum().item()
    return total_loss / n, top1 / n, top5 / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--out", default=None, help="output folder (default runs/<model>)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=None, help="default: 1 for gru, 3 for cnn")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument(
        "--patience",
        type=int,
        default=15,
        help="stop after this many epochs without a better val accuracy",
    )
    ap.add_argument(
        "--mirror_p",
        type=float,
        default=0.0,
        help="probability of the left/right flip augmentation",
    )
    ap.add_argument("--no_aug", action="store_true", help="train without augmentation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--smoke", action="store_true", help="2 epochs x 3 batches, only to check that it runs"
    )
    args = ap.parse_args()
    if args.layers is None:
        args.layers = DEFAULT_LAYERS.get(args.model, 1)

    max_batches = 0
    if args.smoke:
        args.epochs, max_batches = 2, 3
        args.out = args.out or "runs/smoke"
    out = Path(args.out or f"runs/{args.model}")
    out.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    aug = (
        AugConfig(p_time=0, p_affine=0, noise=0, p_hand_drop=0, mirror_p=0)
        if args.no_aug
        else AugConfig(mirror_p=args.mirror_p)
    )
    loaders, n_classes = make_loaders(args.processed, args.batch_size, aug=aug, seed=args.seed)
    n_features = loaders["train"].dataset.X.shape[2]

    cfg = {
        "n_features": n_features,
        "n_classes": n_classes,
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
    }
    model = build_model(args.model, **cfg).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    print(f"model: {args.model} | parameters: {count_params(model):,} | device: {device}")
    print(
        f"train {len(loaders['train'].dataset)} | val {len(loaders['val'].dataset)} | classes {n_classes}"
        f" | augmentation: {'off' if args.no_aug else 'on'} | mirror_p {args.mirror_p}"
    )

    history, best_acc, best_loss, best_epoch, bad = [], -1.0, 1e9, 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, loaders["train"], loss_fn, device, opt, max_batches)
        va_loss, va_acc, va_top5 = run_epoch(
            model, loaders["val"], loss_fn, device, None, max_batches
        )
        sched.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "val_top5": va_top5,
                "lr": opt.param_groups[0]["lr"],
            }
        )
        print(
            f"epoch {epoch:3d}/{args.epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f}"
            f" | val loss {va_loss:.3f} acc {va_acc:.3f} top5 {va_top5:.3f}"
            f" | {time.time() - t0:.1f}s",
            flush=True,
        )

        if va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss):
            best_acc, best_loss, best_epoch, bad = va_acc, va_loss, epoch, 0
            torch.save(
                {
                    "model": args.model,
                    "config": cfg,
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": va_acc,
                },
                out / "best.pt",
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no better val accuracy for {args.patience} epochs")
                break

    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    print(f"\nbest epoch {best_epoch}: val accuracy {best_acc:.3f}")
    print(f"saved: {out / 'best.pt'}  (+ history.csv, config.json)")
    print("test set not used; it is evaluated once at the end, after the models are compared")


if __name__ == "__main__":
    main()
