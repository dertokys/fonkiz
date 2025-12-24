from __future__ import annotations
from pathlib import Path
import numpy as np
import torch

from app.ml.model import ParamsPredictor

def predict_params(features: np.ndarray, ckpt_path: str | Path, device: str = "cpu") -> np.ndarray:
    obj = torch.load(str(Path(ckpt_path)), map_location="cpu")
    in_dim = int(obj["in_dim"])
    out_dim = int(obj["out_dim"])
    x_mean = obj["x_mean"].numpy().astype(np.float32)
    x_std = obj["x_std"].numpy().astype(np.float32)

    x = features.astype(np.float32).reshape(1, -1)
    if x.shape[1] != in_dim:
        raise ValueError(f"Feature dim mismatch: got {x.shape[1]}, expected {in_dim}")
    xn = (x - x_mean) / x_std

    dev = torch.device(device)
    model = ParamsPredictor(in_dim=in_dim, out_dim=out_dim).to(dev)
    model.load_state_dict(obj["model"])
    model.eval()

    with torch.no_grad():
        y = model(torch.from_numpy(xn).to(dev)).cpu().numpy().astype(np.float32)
    if y.shape[1] != out_dim:
        raise ValueError("Output dim mismatch")
    return y[0]