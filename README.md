# Vesuvius Surface Detection: Fast Patch → Train → Kaggle Handoff (RunPod/H100)

This repo is a time optimized, end to end pipeline for the Kaggle Vesuvius surface detection workflow:

1) Patch extraction (3D) from the Kaggle dataset into sharded NPZ files  
2) Training (PyTorch, 3D U Net style) with AMP on GPU  
3) Checkpoint handoff to Kaggle for final inference and submission

The scripts are designed to run cleanly on RunPod GPU templates (H100 recommended), and to minimize I O bottlenecks.

---

## What’s inside

- extract_patches.py  
  Extracts 3D patches from train_images and train_labels into shard files:
  - shard_00000.npz, shard_00001.npz, ...
  - Each shard stores:
    - x: uint16 (N, 96, 96, 96) volume patches
    - y: uint8  (N, 96, 96, 96) label patches (0 bg, 1 papyrus, 2 void)
    - meta: patch origins (id, z, y, x, category)

  Includes a hotfix mode that preloads volumes into RAM and caches coordinates, which makes extraction minutes instead of hours on high RAM machines.

- train_runpod.py  
  Trains a 3D model on the shards and writes:
  - combo8_best.pth
  - combo8_last.pth

  Uses:
  - Mixed precision (--amp)
  - Masking for void labels (ignore unlabeled voxels)
  - Worker safe DataLoader settings
  - A final evaluation pass to ensure combo8_best.pth exists even for short runs

- runpod_setup.sh (optional)  
  Installs lightweight dependencies such as tifffile and pandas.

---

## Dataset layout (required)

Point --data_root to a folder that contains:

data_root/
  train.csv
  train_images/
    <id>.tif
  train_labels/
    <id>.tif
  test.csv                (optional for training)
  test_images/            (optional for training)

Labels are expected to be:
- 0 background (labeled)
- 1 papyrus (labeled)
- 2 void or unlabeled (ignored during training)

---

## Quickstart: RunPod / H100 workflow

### 1) Setup folders

```bash
mkdir -p /workspace/data /workspace/patches96 /workspace/ckpts_combo8 /workspace/code

Put your dataset under:
/workspace/data

Put scripts under:
/workspace/code

2) Install dependencies (if needed)
pip install -q tifffile pandas
python3 -c "import tifffile, pandas, torch; print('ok')"
Step A: Extract patches (fast, sharded output)

Recommended command:

python3 /workspace/code/extract_patches.py \
  --data_root /workspace/data \
  --out_dir   /workspace/patches96 \
  --patch_size 96 \
  --n_patches 60000 \
  --shard_size 512 \
  --stride_enum 32

What you get:

/workspace/patches96/
shard_00000.npz
shard_00001.npz
...

Notes:

Shards reduce file open overhead compared to saving tens of thousands of individual tensors.

stride_enum controls the coordinate grid used for sampling candidate patch locations.

The extractor uses category biased sampling (positive, boundary, negative) to balance training.

Step B: Train (short cycle, H100 friendly)

Recommended “hail mary” run:

python3 /workspace/code/train_runpod.py \
  --patch_dir /workspace/patches96 \
  --out_dir /workspace/ckpts_combo8 \
  --epochs 2.5 \
  --batch_size 32 \
  --max_lr 2e-3 \
  --num_workers 16 \
  --gap_iters 2 \
  --amp \
  --clip 1.0

Outputs:

/workspace/ckpts_combo8/
combo8_best.pth
combo8_last.pth

Key options:

--epochs 2.5 gives a strong model fast, ideal under time constraints

--amp enables mixed precision for speed on modern GPUs

--gap_iters controls ring dilation steps if your training version synthesizes a “gap” ring class

--clip 1.0 stabilizes training

Step C: Kaggle handoff (inference notebook)

Download combo8_best.pth from RunPod

Kaggle → Datasets → New Dataset → upload the .pth

Attach dataset to your inference notebook

Hardcode checkpoint path inside the notebook, for example:

CKPT_PATH = "/kaggle/input/<your-dataset-name>/combo8_best.pth"

Then run your Kaggle inference notebook end to end and submit.

Common problems
Patch extraction is slow

Use the RAM preload version and coordinate caching (recommended). If you are still slow:

Confirm your dataset is on the Volume Disk (/workspace) not container disk

Increase Volume Disk to 200GB+ to avoid failures and swapping

Out of disk

Increase RunPod Volume Disk to at least:

200GB minimum

300GB preferred if you store both dataset and shards

Dataloader crashes with workers

If you see worker errors:

reduce --num_workers to 8 (often stable and still fast)

ensure your dataset shards are on the volume disk

No combo8_best.pth saved

Short runs may not hit periodic evaluation. This repo includes a final evaluation pass to ensure a best checkpoint gets written.

Suggested time boxed execution plan

If you are racing a deadline:

Download dataset onto pod (Kaggle CLI preferred)

Extract patches (target: minutes, not hours)

Train for 2 to 3 epochs with AMP (target: under 1 hour on H100)

Upload checkpoint to Kaggle dataset

Run Kaggle inference notebook and submit

License

MIT or your preferred license.

Acknowledgements

Built for Kaggle Vesuvius surface detection workflows and rapid GPU iteration.
