from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from app.ml.model import ParamsPredictor

class XYDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.Y = torch.from_numpy(Y.astype(np.float32))

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        return self.X[idx], self.Y[idx]

def train_model(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    ckpt_path: str | Path,
    epochs: int = 40,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: str = "cpu",
    resume: bool = True,
) -> dict:
    dev = torch.device(device)
    in_dim = int(X.shape[1])
    out_dim = int(Y.shape[1])

    x_mean = X.mean(axis=0, keepdims=True).astype(np.float32)
    x_std = (X.std(axis=0, keepdims=True).astype(np.float32) + 1e-6)

    Xn = (X - x_mean) / x_std

    model = ParamsPredictor(in_dim=in_dim, out_dim=out_dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    loss_fn = nn.MSELoss()

    ckpt_p = Path(ckpt_path)
    if resume and ckpt_p.exists():
        obj = torch.load(str(ckpt_p), map_location="cpu")
        model.load_state_dict(obj["model"])
        opt.load_state_dict(obj["opt"])

    ds = XYDataset(Xn, Y)
    dl = DataLoader(ds, batch_size=int(batch_size), shuffle=True, drop_last=False)

    model.train()
    for _ in range(int(epochs)):
        for xb, yb in dl:
            xb = xb.to(dev)
            yb = yb.to(dev)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "x_mean": torch.from_numpy(x_mean),
            "x_std": torch.from_numpy(x_std),
            "in_dim": in_dim,
            "out_dim": out_dim,
        },
        str(ckpt_p),
    )

    return {"ok": True, "ckpt_path": str(ckpt_p)}