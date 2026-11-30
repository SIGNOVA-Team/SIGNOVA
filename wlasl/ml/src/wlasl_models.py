"""
Step 5: models.  Every model has the same interface:

    model = build_model("gru", n_features=104, n_classes=100, hidden=128, layers=1, dropout=0.3)
    logits = model(x, lengths)      # x: (B, T, F) float, lengths: (B,) real frame counts -> (B, n_classes)

Padding (the zeros after `length`) is ignored by the model, so the same clip gives the same
answer whatever max_len we pad it to.  More models are added to MODELS in steps 6 and 7.

Models: "gru" (BiGRU), "cnn" (1D convolutions), "transformer" (small encoder).
Self-test (inside the .venv):   python wlasl_models.py
"""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class GRUClassifier(nn.Module):
    """(Bi)GRU over the frames, the final hidden state goes to a small classifier head."""

    def __init__(
        self, n_features=104, n_classes=100, hidden=128, layers=1, dropout=0.3, bidirectional=True
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.gru = nn.GRU(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if layers > 1 else 0.0,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.Linear(out_dim, n_classes)
        )

    def forward(self, x, lengths):
        lengths = lengths.clamp(min=1, max=x.size(1)).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)  # h: (layers * directions, B, hidden)
        feat = torch.cat([h[-2], h[-1]], dim=1) if self.bidirectional else h[-1]
        return self.head(feat)


class CNN1DClassifier(nn.Module):
    """Stack of 1D convolutions over time. After every block the padded frames are set back to 0,
    then mean + max pooling over the real frames only, then a small classifier head."""

    def __init__(self, n_features=104, n_classes=100, hidden=128, layers=3, dropout=0.3, kernel=5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        ch = n_features
        for _ in range(layers):
            self.convs.append(nn.Conv1d(ch, hidden, kernel, padding=kernel // 2))
            self.norms.append(nn.LayerNorm(hidden))  # per frame, so padding cannot change it
            ch = hidden
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2), nn.Dropout(dropout), nn.Linear(hidden * 2, n_classes)
        )

    def forward(self, x, lengths):
        T = x.size(1)
        lengths = lengths.clamp(min=1, max=T).to(x.device)
        mask = (
            (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).unsqueeze(2).to(x.dtype)
        )
        h = x * mask  # (B, T, F)
        for conv, norm in zip(self.convs, self.norms, strict=False):
            h = conv(h.transpose(1, 2)).transpose(1, 2)  # (B, T, hidden)
            h = self.drop(torch.relu(norm(h))) * mask
        mean = h.sum(dim=1) / lengths[:, None].to(h.dtype)
        mx = h.masked_fill(mask == 0, -1e9).max(dim=1).values
        return self.head(torch.cat([mean, mx], dim=1))


class TransformerClassifier(nn.Module):
    """Small Transformer encoder: frame features -> linear -> + position -> self-attention layers
    (padded frames are masked out) -> mean over the real frames -> classifier head."""

    def __init__(
        self, n_features=104, n_classes=100, hidden=128, layers=2, dropout=0.3, heads=4, max_len=512
    ):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(n_features, hidden), nn.LayerNorm(hidden), nn.Dropout(dropout)
        )
        pe = torch.zeros(max_len, hidden)  # fixed sine/cosine position code
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, hidden, 2).float() * (-math.log(10000.0) / hidden))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        layer = nn.TransformerEncoderLayer(
            hidden,
            heads,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_classes)
        )

    def forward(self, x, lengths):
        T = x.size(1)
        lengths = lengths.clamp(min=1, max=T).to(x.device)
        valid = torch.arange(T, device=x.device)[None, :] < lengths[:, None]  # True = real frame
        h = self.encoder(self.inp(x) + self.pe[:T], src_key_padding_mask=~valid)
        pooled = (h * valid.unsqueeze(2).to(h.dtype)).sum(dim=1) / lengths[:, None].to(h.dtype)
        return self.head(pooled)


MODELS = {"gru": GRUClassifier, "cnn": CNN1DClassifier, "transformer": TransformerClassifier}
DEFAULT_LAYERS = {"gru": 1, "cnn": 3, "transformer": 2}


def build_model(name, **kwargs):
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}', choose from {list(MODELS)}")
    if kwargs.get("layers") is None:
        kwargs["layers"] = DEFAULT_LAYERS.get(name, 1)
    return MODELS[name](**kwargs)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name in MODELS:
        torch.manual_seed(0)
        m = build_model(name, n_features=104, n_classes=100).eval()
        x = torch.randn(4, 80, 104)
        L = torch.tensor([80, 50, 20, 5])
        out = m(x, L)
        if out.shape != (4, 100):
            raise AssertionError(f"{name}: wrong output shape {tuple(out.shape)}")

        # changing only the padding must not change the output
        x2 = x.clone()
        x2[1, 50:] = torch.randn(30, 104) * 5
        x2[2, 20:] = torch.randn(60, 104) * 5
        x2[3, 5:] = torch.randn(75, 104) * 5
        if not torch.allclose(m(x2, L), out, atol=1e-5):
            raise AssertionError(f"{name}: padding is leaking into the output")

        m.train()
        loss = nn.functional.cross_entropy(m(x, L), torch.tensor([1, 2, 3, 4]))
        loss.backward()
        if not all(p.grad is not None for p in m.parameters()):
            raise AssertionError(f"{name}: some parameters get no gradient")
        print(
            f"{name}: self-test passed | parameters: {count_params(m):,} | output {tuple(out.shape)}"
        )
