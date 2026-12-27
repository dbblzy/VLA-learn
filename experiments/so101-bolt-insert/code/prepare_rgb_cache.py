"""Decode the two SO-101 insert videos into a resized RGB NumPy cache.

The cache has shape (2, frames, 192, 256, 3), matching the LeRobot Pi0.5
fine-tuning input used in the previous SO-101 experiments. It is intentionally
kept outside Git because it is a generated multi-GB file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


def read_table(data_dir: Path):
    return pq.read_table(data_dir / "data").sort_by("index")


def decode_video(path: Path, out: np.ndarray, camera_index: int, expected: int) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= expected:
            raise RuntimeError(f"Video {path} has more than {expected} frames")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (256, 192), interpolation=cv2.INTER_AREA)
        out[camera_index, i] = frame
        i += 1
        if i % 2000 == 0:
            print(f"{path.name}: {i}/{expected}", flush=True)
    cap.release()
    if i != expected:
        raise RuntimeError(f"Video {path} has {i} frames; parquet has {expected}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    table = read_table(args.data)
    expected = table.num_rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        old = np.load(args.out, mmap_mode="r")
        if old.shape == (2, expected, 192, 256, 3) and old.dtype == np.uint8:
            print(f"Cache already exists: {args.out} shape={old.shape}", flush=True)
            return
        raise RuntimeError(f"Existing cache has wrong shape: {old.shape}, {old.dtype}")

    front = args.data / "videos" / "observation.images.front" / "chunk-000" / "file-000.mp4"
    wrist = args.data / "videos" / "observation.images.wrist" / "chunk-000" / "file-000.mp4"
    cache = np.lib.format.open_memmap(
        args.out, mode="w+", dtype=np.uint8, shape=(2, expected, 192, 256, 3)
    )
    try:
        decode_video(front, cache, 0, expected)
        decode_video(wrist, cache, 1, expected)
        cache.flush()
    finally:
        del cache
    check = np.load(args.out, mmap_mode="r")
    print(f"Wrote {args.out}: shape={check.shape}, dtype={check.dtype}", flush=True)


if __name__ == "__main__":
    main()
