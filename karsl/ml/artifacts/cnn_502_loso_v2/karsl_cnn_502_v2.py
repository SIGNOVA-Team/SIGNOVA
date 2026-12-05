import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

MODEL_VERSION = "karsl_cnn_502_all_signers_v2"
CALIBRATION_VERSION = "loso_temperature_v1"


class CNN(nn.Module):
    def __init__(self, in_dim=334, num_classes=502):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_dim, 128, 5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Conv1d(128, 192, 3, padding=1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Conv1d(192, 256, 3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.30), nn.Linear(512, num_classes))

    def forward(self, x):
        h = self.encoder(x.transpose(1, 2))
        return self.head(torch.cat((h.mean(dim=2), h.amax(dim=2)), dim=1))


def expand(xb):
    a = xb.reshape(-1, 32, 50, 3)
    xy, v = a[..., :2], a[..., 2:3]
    parts = [xb]
    for start in (8, 29):
        h = xy[:, :, start : start + 21]
        hv = v[:, :, start : start + 21]
        wrist = h[:, :, :1]
        size = torch.linalg.norm(h[:, :, 9:10] - wrist, dim=-1, keepdim=True)
        ok = ((hv[:, :, :1] > 0) & (hv[:, :, 9:10] > 0) & (size > 1e-3)).float()
        local = (h - wrist) / torch.where(ok > 0, size, torch.ones_like(size)) * hv * ok
        parts.append(local.reshape(len(xb), 32, 42))
    vel = torch.zeros_like(xy)
    vel[:, 1:] = (xy[:, 1:] - xy[:, :-1]) * v[:, 1:] * v[:, :-1]
    parts.append(vel.reshape(len(xb), 32, 100))
    return torch.cat(parts, dim=2)


class KArSL502V2:
    def __init__(self, folder, device="cpu"):
        folder = Path(folder)
        saved = torch.load(
            folder / "cnn_502_all_signers_v2.pt", map_location=device, weights_only=True
        )
        self.config = saved["config"]
        self.calibration = json.loads((folder / "calibration.json").read_text())
        self.device = device
        self.model = CNN(self.config["in_dim"], self.config["num_classes"])
        self.model.load_state_dict(saved["model_state_dict"])
        self.model.to(device).eval()

    def predict(self, features, top_k=3):
        x = np.asarray(features, dtype=np.float32)
        if list(x.shape) != list(self.config["input_shape"]):
            raise ValueError(f"expected shape {self.config['input_shape']}, got {list(x.shape)}")
        if not np.isfinite(x).all():
            raise ValueError("features contain NaN or infinity")
        if not isinstance(top_k, int) or not 1 <= top_k <= self.config["num_classes"]:
            raise ValueError("invalid top_k")
        batch = torch.from_numpy(x)[None].to(self.device)
        with torch.no_grad():
            logits = self.model(expand(batch))[0]
        probs = (logits / self.calibration["temperature"]).softmax(0)
        top = probs.topk(top_k)
        threshold = self.calibration["threshold"]
        accepted = threshold is not None and float(top.values[0]) >= threshold
        return {
            "status": "accepted" if accepted else "uncertain",
            "class_id": int(top.indices[0]) + 1 if accepted else None,
            "confidence": round(float(top.values[0]), 6),
            "top_k": [
                {"class_id": int(i) + 1, "score": round(float(v), 6)}
                for v, i in zip(top.values, top.indices, strict=False)
            ],
            "model_version": MODEL_VERSION,
            "calibration_version": CALIBRATION_VERSION,
        }
