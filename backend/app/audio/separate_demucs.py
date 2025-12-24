from __future__ import annotations

from pathlib import Path
import hashlib
import os
import subprocess
import sys

import torch


def _sha1_file(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _pick_latest_dir(root: Path) -> Path:
    dirs = [p for p in root.glob("*") if p.is_dir()]
    if not dirs:
        raise RuntimeError(f"No directories found in {root}")
    return max(dirs, key=lambda p: p.stat().st_mtime)


def _discover_stems(track_dir: Path) -> dict[str, Path]:
    """
    Забираем ВСЕ *.wav, которые демакс положил в папку трека.
    Часто там бывает mixture/mix — его пропускаем.
    """
    stems: dict[str, Path] = {}
    for p in track_dir.glob("*.wav"):
        name = p.stem.strip().lower()
        if name in ("mixture", "mix"):
            continue
        stems[name] = p

    if not stems:
        raise RuntimeError(f"No stem wav files found in {track_dir}")

    return stems


def separate(
    input_wav: str | Path,
    *,
    cache_root: str | Path,
    model: str,
    device: str = "auto",
) -> dict[str, Path]:
    inp = Path(input_wav)
    if not inp.exists():
        raise FileNotFoundError(str(inp))

    dev = (device or "auto").strip().lower()
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev not in ("cuda", "cpu"):
        dev = "cpu"

    key = _sha1_file(inp) + f".{model}.{dev}"
    out_root = Path(cache_root) / "demucs" / key
    out_root.mkdir(parents=True, exist_ok=True)

    done_flag = out_root / "_done.txt"

    if done_flag.exists():
        stems_cached: dict[str, Path] = {}
        for p in out_root.glob("*.wav"):
            name = p.stem.strip().lower()
            if name in ("mixture", "mix"):
                continue
            stems_cached[name] = p

        if stems_cached:
            return stems_cached

    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        model,
        "--device",
        dev,
        "--out",
        str(out_root / "_demucs_out"),
        str(inp),
    ]
    env = os.environ.copy()
    subprocess.run(cmd, check=True, env=env)

    model_dir = out_root / "_demucs_out" / model
    track_dir = _pick_latest_dir(model_dir)

    stems_src = _discover_stems(track_dir)

    stems_dst: dict[str, Path] = {}
    for name, p in stems_src.items():
        dst = out_root / f"{name}.wav"
        dst.write_bytes(p.read_bytes())
        stems_dst[name] = dst

    done_flag.write_text("ok", encoding="utf-8")
    return stems_dst