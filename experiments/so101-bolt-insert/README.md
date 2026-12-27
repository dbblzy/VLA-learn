# SO-101 bolt insertion: π0.5 → OpenPIE-0.6 → OpenPIE-0.6 + RECAP

This experiment uses the 50-episode SO-101 bolt-insertion demonstrations:

> Pick up the white bolt and insert it into the white hole

The dataset is kept in [`dataset/`](dataset/) in LeRobot v3 format. The code in
[`code/`](code/) is runnable on the training server after the local cache and
model paths are prepared.

> **Model naming note.** `OpenPIE-0.6` in this experiment refers to the
> community checkpoint/implementation from `exla-ai/openpie-0.6`. It is not an
> official Physical Intelligence π0.6 checkpoint. The experiment is therefore
> recorded as **OpenPIE-0.6**, not as an official π0.6 reproduction.

## Dataset and split

- 50 episodes, 33,319 frames, 30 FPS
- Two cameras: `observation.images.front` and `observation.images.wrist`
- State/action: six SO-101 joint values
- Action horizon: 50 steps
- Validation episodes: `4, 9, 14, 19, 24, 29, 34, 39, 44, 49`
- Training episodes: the other 40 episodes

Validation is held out by whole episode, not by randomly mixing frames from the
same demonstration into train and validation.

## Server run layout

The run was performed on `lizhiyao@36.150.165.77` (`node5`) using an A800 80 GB,
primarily on `GPU7`. Generated files are outside Git at:

```text
/data/personal/lizhiyao/VLA-learn-runs/so101-bolt-insert-20261227/
├── cache/rgb.npy
├── models/openpie-0.6/policy.safetensors
├── models/openpie-0.6/value_fn.safetensors
├── runs/pi05/
├── runs/openpie06/
└── runs/openpie06-recap/
```

The generated RGB cache is resized to `(2, 33319, 192, 256, 3)` and is not
committed. OpenPIE-0.6 base files are also kept out of Git because they are
multi-gigabyte model files.

## Important action-space adapter

OpenPIE-0.6's released checkpoint uses 14 state/action dimensions. SO-101 has
six. This experiment uses the explicit adapter:

```text
SO-101 normalized state/action [d0..d5]
        → OpenPIE dimensions [d0..d5, 0, 0, 0, 0, 0, 0, 0, 0]
        → loss is computed only on dimensions d0..d5
```

For OpenPIE image inputs, the front camera is `base_0_rgb` and the wrist camera
is supplied to both wrist slots because this robot has one wrist camera. This
is an adaptation for the SO-101 experiment, not a claim that the 14-D dual-arm
semantics are identical.

## Training stages

### 1. π0.5

`train_pi05_insert.py` fine-tunes the local Pi0.5 action expert while freezing
the vision/language backbone. It saves the best and final trainable expert
weights plus normalization and validation JSON.

### 2. OpenPIE-0.6

`train_openpie06.py` loads `exla-ai/openpie-0.6/policy.safetensors`, verifies
that the FLA PyTorch architecture can load it, freezes the PaliGemma backbone,
and fine-tunes the 2B action expert using the six-dimensional adapter above.

### 3. OpenPIE-0.6 + RECAP

`train_openpie06_recap.py` is labeled **offline/bootstrap RECAP-style**. The
current data contains successful demonstrations only; it does not contain
online rollouts, failures, rewards, or human takeovers. The script therefore
trains a small remaining-time value model from demonstration progress and uses
its predicted one-step progress to reweight the policy loss. It must not be
presented as a full online RECAP reproduction.

The remaining-time target is the local number of frames left in the episode:
`episode_length - 1 - frame_index`. This detail matters because the dataset's
`episode_index` and `frame_index` use different coordinate systems.

## Results — 2026-12-27

The JSON files in [`results/2026-12-27/`](results/2026-12-27/) are the raw small
summaries copied from the server. The validation metric is normalized action
MAE over the first eight predicted action steps. For the OpenPIE stages the
reported evaluation used the first 128 held-out validation starts to keep
sampling time manageable; π0.5 used all 1,431 held-out starts. Therefore the
numbers are useful for tracking each run, but should not be treated as a
perfect apples-to-apples ranking across stages.

| Stage | Training steps | Best step | Validation MAE | Wall time | Peak training memory |
|---|---:|---:|---:|---:|---:|
| π0.5 | 5,000 | 5,000 | 0.081343 | 136.6 min | 68.87 GB |
| OpenPIE-0.6 behavior cloning | 3,000 | 3,000 | 1.076543 | 38.3 min | 41.53 GB |
| OpenPIE-0.6 + offline/bootstrap RECAP-style | 1,500 | 1,500 | 0.965656 | 21.2 min | 41.52 GB |

The offline/bootstrap value model reached a validation remaining-frame RMSE of
`108.40` frames, with a maximum episode length of `1,171` frames. This is a
small auxiliary value model, not the 1.31B OpenPIE value checkpoint and not an
online reward/value model trained from robot rollouts.

## Reproducing on the server

```bash
# Environment used for Pi0.5
export PI_PY=/data/personal/lizhiyao/VLA-learn-runs/so101-dp-20261214/.venv/bin/python

# Environment used for OpenPIE/FLA
export FLA_PY=/data/personal/lizhiyao/miniconda3/envs/vla-fla/bin/python
export PYTHONPATH=/data/personal/lizhiyao/VLA-learn-runs/so101-vla-20261214/pi_deps:/data/personal/lizhiyao/work/fla/src:$PWD/code
```

Create the RGB cache:

```bash
$PI_PY code/prepare_rgb_cache.py \
  --data /data/personal/lizhiyao/work/vla-insert/dataset \
  --out /data/personal/lizhiyao/VLA-learn-runs/so101-bolt-insert-20261227/cache/rgb.npy
```

Run the Pi0.5 stage:

```bash
CUDA_VISIBLE_DEVICES=7 $PI_PY code/train_pi05_insert.py \
  --base /data/personal/lizhiyao/VLA-learn-runs/so101-vla-20261214/base \
  --data /data/personal/lizhiyao/work/vla-insert/dataset \
  --cache cache/rgb.npy --out runs/pi05 \
  --steps 5000 --batch 16 --eval-every 1000
```

Run OpenPIE-0.6 behavior cloning:

```bash
CUDA_VISIBLE_DEVICES=7 $FLA_PY code/train_openpie06.py \
  --policy models/openpie-0.6/policy.safetensors \
  --base /data/personal/lizhiyao/VLA-learn-runs/so101-vla-20261214/base \
  --data /data/personal/lizhiyao/work/vla-insert/dataset \
  --cache cache/rgb.npy --out runs/openpie06 \
  --steps 3000 --batch 2 --eval-every 1000 --eval-limit 128 --lr 1e-5
```

Run the offline/bootstrap RECAP-style stage from the OpenPIE adapter:

```bash
CUDA_VISIBLE_DEVICES=7 $FLA_PY code/train_openpie06_recap.py \
  --policy models/openpie-0.6/policy.safetensors \
  --policy-adapter runs/openpie06/best_trainable.safetensors \
  --base /data/personal/lizhiyao/VLA-learn-runs/so101-vla-20261214/base \
  --data /data/personal/lizhiyao/work/vla-insert/dataset \
  --cache cache/rgb.npy --out runs/openpie06-recap \
  --value-steps 1000 --value-batch 256 \
  --policy-steps 1500 --policy-batch 2 --eval-every 500 --eval-limit 128 \
  --value-lr 1e-3 --policy-lr 5e-6
```

The final trainable adapters are copied back to the local machine under:

```text
D:\VLA-models\so101-bolt-insert-20261227\
├── pi05\
├── openpie06\
└── openpie06-recap\
```

The large base checkpoints and trainable adapters are intentionally **not**
uploaded to GitHub. Only code, small metric summaries, and documentation are
tracked in this repository.
