"""Downstream heads: a small network trained on frozen features, in the state that is best on the validation units.

Features and targets stay on the device. Everything random in a run (initial weights, order of the training units) follows from
its seed and is drawn on the CPU.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # repeatable matrix products on the GPU

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import score
from .splits import TEST, TRAIN, VAL

LOSS = {
    "regression": F.mse_loss,
    "classification": F.cross_entropy,
    "distribution": lambda out, y: F.kl_div(F.log_softmax(out, dim=1), y, reduction="batchmean"),
}
EVAL_BATCH = 65536


def batch_size(n_units: int, usual: int = 512) -> int:
    """Units per training step in a country: 32 where it has fewer than 20,000 units, otherwise the usual number."""
    return 32 if n_units < 20_000 else usual


def repeatable() -> None:
    """Makes PyTorch give the same results in every run on the same type of GPU. New
    memory is not filled with a fixed value, which saves a tenth of the time."""
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False


class Features:
    """Rows of a feature matrix, kept in half precision on the device and scaled to length one when they are read.

    A row of zeros marks a unit without an embedding and stays zero. ``X`` is an array or tensor, or an object that computes
    half-precision rows when it is read (``cityrep.features.Located``).
    """

    def __init__(self, X, device="cpu", unit_length: bool = True):
        self.X = torch.as_tensor(X).to(device, torch.float16) if isinstance(X, (np.ndarray, torch.Tensor)) else X
        self.unit_length, self.dim = unit_length, self.X.shape[1]

    def __getitem__(self, i):
        x = self.X[i].float()
        return x / x.norm(dim=1, keepdim=True).clamp_min(1e-6) if self.unit_length else x

    def covered(self) -> np.ndarray:
        """Whether each unit has an embedding."""
        rows = range(0, self.X.shape[0], 1 << 20)
        if not isinstance(self.X, torch.Tensor):
            return np.ones(self.X.shape[0], bool)
        return torch.cat([(self.X[i : i + (1 << 20)] != 0).any(1) for i in rows]).cpu().numpy()


class Head(nn.Module):
    """One hidden layer with ReLU; ``hidden=0`` gives a linear head."""

    def __init__(self, d_in: int, d_out: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, d_out)) if hidden else nn.Linear(d_in, d_out)

    def forward(self, x):
        return self.net(x)


def fit(X, y: torch.Tensor, kind: str, n_out: int, train, val, seed: int, *, hidden=1024, lr=1e-3, batch=512, epochs=100, patience=None):
    """Train one head and return it in the state with the lowest validation loss, with that loss and the number of epochs run.

    ``X`` gives the features of unit indices (``Features`` or anything with ``dim`` and ``[index]``); ``y``, ``train`` and
    ``val`` are tensors on the training device. Training runs for ``epochs`` epochs; with ``patience`` it
    stops earlier, after that many epochs without a better validation loss.
    """
    device = y.device
    torch.manual_seed(seed)
    model = Head(X.dim, n_out, hidden).to(device)
    order_rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=True)
    loss_fn = LOSS[kind]
    best, best_state, wait, epoch = float("inf"), None, 0, 0
    for epoch in range(1, epochs + 1):
        order = train[torch.randperm(len(train), generator=order_rng).to(device)]
        for i in order.split(batch):
            loss = loss_fn(model(X[i]), y[i])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            total = sum(loss_fn(model(X[i]), y[i]).double() * len(i) for i in val.split(max(batch, EVAL_BATCH)))
        current = float(total) / len(val)
        if current + 1e-8 < best:
            best, wait = current, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if patience is not None and wait >= patience:
                break
    if best_state is None:
        raise FloatingPointError("The validation loss was never finite; check the features and the labels.")
    model.load_state_dict(best_state)
    return model, best, epoch


@torch.no_grad()
def predict(model: Head, X, index) -> torch.Tensor:
    return torch.cat([model(X[i]) for i in index.split(EVAL_BATCH)])


def run_seed(X, y, kind: str, n_out: int, split: np.ndarray, seed: int, device: str = "cuda:0", **head):
    """Train and score one head. Regression targets are standardised with the mean and deviation of the training units.

    Returns a dictionary of scores and run information, the outputs on the test units and the head.
    """
    split = np.asarray(split)
    train, val, test = (torch.from_numpy(np.flatnonzero(split == part)).to(device) for part in (TRAIN, VAL, TEST))
    y = torch.from_numpy(np.array(y)).to(device)
    info = {}
    if kind == "regression":
        y = y.double().reshape(-1, 1)
        mean, std = float(y[train].mean()), max(float(y[train].std(correction=0)), 1e-6)
        y = ((y - mean) / std).float()
        info = {"train_mean": mean, "train_std": std}
    elif kind == "classification":
        y = y.long()
    model, best, epochs = fit(X, y, kind, n_out, train, val, seed, **head)
    out = predict(model, X, test)
    scores = score(kind, y[test].cpu().numpy(), out.double().cpu().numpy())
    return {"seed": int(seed), **scores, "val_loss": best, "epochs": epochs, "n_train": len(train), "n_val": len(val), "n_test": len(test), **info}, out, model
