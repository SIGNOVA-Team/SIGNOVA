from pathlib import Path
import sys
import json
import random
import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent

sys.path.insert(
    0, str(ROOT / "sli-ai-main" / "sli-ai-main")
)

from training.sentences import model as M
from training.sentences import data as D
from training.sentences import ctc

SEED = 42
EPOCHS = 10
BATCH_SIZE = 4
LR = 3e-5
PATIENCE = 3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

print("Device:", device)

DATA = ROOT / "finetuning_data"
OUT = ROOT / "finetuning_output"
OUT.mkdir(exist_ok=True)

checkpoint = torch.load(
    ROOT / "sli-sentences-phone-v1.pt",
    map_location="cpu",
    weights_only=True
)

model = M.SignCTC(
    checkpoint["n_classes"],
    **checkpoint["arch"],
    dropout=checkpoint.get("dropout", 0.1)
)

model.load_state_dict(checkpoint["state"], strict=True)
model.to(device)

vocab = json.loads(
    (DATA / "vocab.json").read_text(encoding="utf-8-sig")
)

token_to_id = {
    word: i + 1
    for i, word in enumerate(vocab["glosses"])
}

assert len(token_to_id) + 1 == checkpoint["n_classes"]

index = json.loads(
    (DATA / "ish_index.json").read_text(encoding="utf-8-sig")
)

with np.load(DATA / "ish_feats.npz") as z:
    features = {k: z[k] for k in z.files}

train_items = []
dev_items = []

for row in index:

    ids = [
        token_to_id[w]
        for w in row["gloss"].split()
    ]

    key = row["id"]
    x = features[key]

    assert x.ndim == 2 and x.shape[1] == 356
    assert np.isfinite(x).all()
    assert ids

    min_ctc_steps = len(ids) + sum(
        a == b for a, b in zip(ids, ids[1:])
    )

    assert (len(x) + 1) // 2 >= min_ctc_steps

    item = (key, ids)
    split = row["splits"]["SI"]

    if split == "train":
        train_items.append(item)
    elif split == "dev":
        dev_items.append(item)
    else:
        raise ValueError(f"Unexpected split: {split}")

assert len(train_items) == 100
assert len(dev_items) == 50

assert not (
    {k for k, _ in train_items}
    & {k for k, _ in dev_items}
)

# Freeze all parameters.
for p in model.parameters():
    p.requires_grad = False

# Unfreeze last two Conformer blocks and CTC head.
for module in [model.blocks[-2], model.blocks[-1], model.head]:
    for p in module.parameters():
        p.requires_grad = True

trainable = [
    p for p in model.parameters()
    if p.requires_grad
]

total = sum(p.numel() for p in model.parameters())
active = sum(p.numel() for p in trainable)

print("\n===== MODEL =====")
print("Total parameters:", total)
print("Trainable parameters:", active)
print(f"Trainable percentage: {100 * active / total:.2f}%")
print("Train samples:", len(train_items))
print("Dev samples:", len(dev_items))


@torch.no_grad()
def evaluate():

    model.eval()

    errors = 0
    tokens = 0
    exact = 0

    for key, target in dev_items:

        x = torch.from_numpy(
            features[key].astype(np.float32)
        )[None].to(device)

        length = torch.tensor(
            [x.shape[1]], device=device
        )

        lp, _ = model(x, length)

        pred, _ = ctc.greedy(
            lp[0].cpu().numpy()
        )

        pred = list(pred)

        errors += int(ctc._edits(target, pred))
        tokens += len(target)
        exact += int(target == pred)

    return {
        "ger": errors / tokens,
        "accuracy": exact / len(dev_items),
        "errors": errors,
        "tokens": tokens
    }


def show(label, metrics):

    print(f"\n===== {label} =====")
    print(f"GER: {100 * metrics['ger']:.2f}%")
    print(f"Exact Match: {100 * metrics['accuracy']:.2f}%")


baseline = evaluate()
show("ORIGINAL MODEL", baseline)

best = baseline["ger"]
best_metrics = baseline
best_epoch = 0

best_state = copy.deepcopy(
    {k: v.cpu() for k, v in model.state_dict().items()}
)

dataset = D.SeqDataset(
    features,
    train_items,
    train=True,
    level="normal",
    seed=SEED
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=D.collate,
    num_workers=0
)

optimizer = torch.optim.AdamW(
    trainable,
    lr=LR,
    weight_decay=0.01
)

loss_fn = nn.CTCLoss(
    blank=0,
    zero_infinity=False
)

history = []
bad_epochs = 0

for epoch in range(1, EPOCHS + 1):

    model.train()

    # Keep frozen layers in evaluation mode.
    model.inp.eval()
    model.sub.eval()

    for block in model.blocks[:4]:
        block.eval()

    losses = []

    bar = tqdm(
        loader,
        desc=f"Epoch {epoch}/{EPOCHS}"
    )

    for x, xl, y, yl in bar:

        x = x.to(device)
        xl = xl.to(device)

        optimizer.zero_grad(set_to_none=True)

        lp, ol = model(x, xl)

        loss = loss_fn(
            lp.float().transpose(0, 1),
            y,
            ol.cpu(),
            yl
        )

        if not torch.isfinite(loss):
            continue

        loss.backward()

        nn.utils.clip_grad_norm_(trainable, 1.0)

        optimizer.step()

        losses.append(loss.item())

        bar.set_postfix(loss=f"{loss.item():.4f}")

    if not losses:
        raise RuntimeError("No valid training batches")

    metrics = evaluate()

    record = {
        "epoch": epoch,
        "loss": sum(losses) / len(losses),
        **metrics
    }

    history.append(record)

    print(json.dumps(record), flush=True)

    if metrics["ger"] < best:

        best = metrics["ger"]
        best_metrics = metrics
        best_epoch = epoch
        bad_epochs = 0

        best_state = copy.deepcopy({
            k: v.cpu()
            for k, v in model.state_dict().items()
        })

        torch.save(
            {
                **checkpoint,
                "state": best_state,
                "epoch": epoch,
                "dev_wer": best
            },
            OUT / "sli-phone-finetuned.pt"
        )

        print("NEW BEST CHECKPOINT SAVED")

    else:
        bad_epochs += 1

    (OUT / "history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8"
    )

    if bad_epochs >= PATIENCE:
        print("EARLY STOPPING")
        break

model.load_state_dict(best_state)

show("BEFORE FINE-TUNING", baseline)
show("BEST MODEL", best_metrics)

print("\nBest epoch:", best_epoch)

print(
    "GER improvement:",
    f"{100 * (baseline['ger'] - best):.2f}",
    "percentage points"
)

summary = {
    "baseline": baseline,
    "best": best_metrics,
    "best_epoch": best_epoch
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

if best_epoch == 0:
    print("DECISION: KEEP ORIGINAL MODEL")
else:
    print("DECISION: FINE-TUNED MODEL IMPROVED")

print("\nFINE-TUNING COMPLETE")
