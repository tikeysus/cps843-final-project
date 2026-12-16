# Setup and Running

Compares SIFT, ORB and SuperPoint + LightGlue on the HPatches dataset, on CPU.
Works on Linux/WSL and macOS. Needs **Python 3.12**, git and about 5 GB of free space.

Run everything from the project's root folder.

## 1. Create the environment

```
python3.12 -m venv .venv
source .venv/bin/activate
```

Run the `source` line again in every new terminal.

## 2. Install the packages

**Linux/WSL only**, run this first to avoid a large GPU download:

```
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

**Both:**

```
pip install -r requirements.txt
```

**macOS only**, if the model download later fails with `CERTIFICATE_VERIFY_FAILED`:

```
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
```

## 3. Download the dataset (1.3 GB)

Skip this if `data/hpatches/hpatches-sequences-release/` already exists.

```
mkdir -p data/hpatches
curl -L -o data/hpatches/hpatches.zip https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip
python -m zipfile -e data/hpatches/hpatches.zip data/hpatches
ls data/hpatches/hpatches-sequences-release | wc -l
```

The last command should print `116`. The zip can then be deleted.

## 4. Quick test (a few minutes)

```
python scripts/run_sweep.py --limit 3
python scripts/evaluate.py test_linux_x86_64     # Linux/WSL
python scripts/evaluate.py test_darwin_arm64     # Mac (Apple silicon)
```

The sweep should end with `30 pairs ok, 0 failed`. In the "All pairs" table, the
`matched` precision should be close to:

| SIFT | ORB | SuperPoint+LightGlue |
|---|---|---|
| 0.693 | 0.701 | 0.890 |

## 5. Full sweep

Commit any code changes first, and don't edit `scripts/` while it runs.

```
python scripts/run_sweep.py
python scripts/evaluate.py
```

Takes roughly 45 minutes on a Ryzen 5 5600X and an estimated 2 hours on an M3 Mac.
If it gets interrupted, continue with `python scripts/run_sweep.py --resume`.

## 6. Timing run

For the runtime table. Close other apps first.

```
python scripts/run_sweep.py --timing
```

## Output

Everything is saved in `results/`, named by machine (`linux_x86_64` or `darwin_arm64`):

| File | Contents |
|---|---|
| `sweep_<machine>.csv` | Precision, match counts and runtime per image pair |
| `sweep_<machine>_homography.csv` | Homography error per pair |
| `sweep_<machine>_filters.csv` | SIFT/ORB ratio test comparison |
| `timing_<machine>.csv` | Repeated runtime measurements |
| `matches_*/` | Saved matches (not in git) |
