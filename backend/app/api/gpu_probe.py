from __future__ import annotations
import time
import torch

def run_gpu_probe(seconds: float = 2.0, size: int = 4096) -> dict:
    if not torch.cuda.is_available():
        return {"ok": False, "reason": "cuda_not_available"}

    device = torch.device("cuda")
    a = torch.randn((size, size), device=device, dtype=torch.float16)
    b = torch.randn((size, size), device=device, dtype=torch.float16)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    iters = 0
    while True:
        c = a @ b
        a = c
        iters += 1
        if time.perf_counter() - t0 >= seconds:
            break

    torch.cuda.synchronize()
    t1 = time.perf_counter()

    return {
        "ok": True,
        "device": str(device),
        "seconds": (t1 - t0),
        "iters": iters,
    }