"""Plain-numpy metrics (no PyTorch), so they are easy to test and reuse."""

import numpy as np


def topk_accuracy(logits, y, k=5):
    """Share of clips whose true class is among the k highest scores."""
    k = min(k, logits.shape[1])
    top = np.argsort(-logits, axis=1)[:, :k]
    return float((top == np.asarray(y)[:, None]).any(axis=1).mean())


def per_class_accuracy(y, pred):
    """{class: (accuracy, number of clips)} for every class that appears in y."""
    y, pred = np.asarray(y), np.asarray(pred)
    return {int(c): (float((pred[y == c] == c).mean()), int((y == c).sum())) for c in np.unique(y)}


def top_confusions(y, pred, n=10):
    """The n most frequent mistakes as [((true, predicted), count), ...]."""
    pairs = {}
    for t, p in zip(np.asarray(y), np.asarray(pred), strict=False):
        if t != p:
            pairs[(int(t), int(p))] = pairs.get((int(t), int(p)), 0) + 1
    return sorted(pairs.items(), key=lambda kv: -kv[1])[:n]


def accuracy_by_group(groups, y, pred):
    """{group: (number of clips, accuracy)}, e.g. the group is the video source of every clip."""
    groups, y, pred = np.asarray(groups), np.asarray(y), np.asarray(pred)
    return {
        str(g): (int((groups == g).sum()), float((y[groups == g] == pred[groups == g]).mean()))
        for g in dict.fromkeys(groups.tolist())
    }
