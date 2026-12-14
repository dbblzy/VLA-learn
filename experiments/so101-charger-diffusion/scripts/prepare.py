"""Cache the two videos as RGB uint8, keeping the original SO-101 frame indices."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2] / "so101-charger-act"
DATA = ROOT / "dataset"
CAMS = ["observation.images.front", "observation.images.wrist"]
N, H, W = 27919, 192, 256


def resize_rgb(frame, camera, out=None):
    """Use the same camera geometry and RGB padding for training and inference."""
    height, width = frame.shape[:2]
    h = round(W * height / width)
    if h != {CAMS[0]: 144, CAMS[1]: 192}[camera]:
        raise ValueError(f"Unexpected aspect ratio for {camera}: {width}x{height}")
    if out is None:
        out = np.empty((H, W, 3), dtype=np.uint8)
    pad = (H - h) // 2
    if pad:
        out[:pad] = out[H - pad :] = (124, 116, 104)
    small = cv2.resize(frame, (W, h), interpolation=cv2.INTER_AREA)
    cv2.cvtColor(small, cv2.COLOR_BGR2RGB, dst=out[pad : pad + h])
    return out


def prepare(folder):
    folder.mkdir(exist_ok=True, parents=True)
    meta = pq.read_table(next((DATA / "meta/episodes").rglob("*.parquet"))).to_pylist()
    assert len(meta) == 50
    dst = folder / "rgb.npy"
    if dst.exists():
        raise FileExistsError(dst)
    tmp = folder / "rgb.partial.npy"
    tmp_array = np.lib.format.open_memmap(tmp, mode="w+", shape=(2, N, H, W, 3), dtype="uint8")
    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    for j, key in enumerate(CAMS):
        files = list((DATA / "videos" / key).rglob("*.mp4"))
        assert len(files) == 1
        video = cv2.VideoCapture(str(files[0]))
        assert video.isOpened() and video.get(cv2.CAP_PROP_FPS) == 30
        for row in meta:
            for edge in ("from", "to"):
                assert round(row[f"videos/{key}/{edge}_timestamp"] * 30) == row[f"dataset_{edge}_index"]
        for i in range(N):
            ok, frame = video.read()
            if not ok:
                raise RuntimeError(f"{key} stopped at frame {i}")
            resize_rgb(frame, key, tmp_array[j, i])
            if (i + 1) % 5000 == 0:
                print(key, i + 1, "elapsed seconds", round(time.perf_counter() - t0, 2), flush=True)
        assert not video.read()[0]
        video.release()
    cv2.imwrite(
        str(folder / "preview.png"),
        cv2.cvtColor(
            np.vstack([np.hstack(tmp_array[:, i]) for i in (100, 300, 500)]), cv2.COLOR_RGB2BGR
        ),
    )
    tmp_array.flush()
    del tmp_array
    tmp.rename(dst)
    print("cached", dst, N, "pairs in", round(time.perf_counter() - t0, 2), "seconds")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    prepare(cli.parse_args().folder)
