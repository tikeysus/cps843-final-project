# Classical vs. learned feature matching on CPU

Feature matching finds the same points in two photos of a scene. It is used for
things like stitching panoramas and building 3D models from photos.

This project compares two classical methods, SIFT and ORB, with a learned one,
SuperPoint + LightGlue. Most published timings for learned matchers use a GPU, so we
ran everything on a CPU to see what the extra accuracy costs on an ordinary computer.
We used pretrained weights and did no training.

We tested all three on the 580 image pairs in
[HPatches](https://huggingface.co/datasets/vbalnt/hpatches), which cover changes in
lighting and viewpoint. Every method gets the same resized images.

| Method | Match precision | Homography error under 1 px | Under 3 px | Time per pair (Apple M3) |
|---|---|---|---|---|
| SIFT | 0.713 | 49.7% | 77.6% | 81 ms |
| ORB | 0.677 | 29.1% | 60.3% | 18 ms |
| SuperPoint + LightGlue | 0.823 | 38.1% | 80.5% | 3610 ms |

SuperPoint + LightGlue finds the most correct matches, but SIFT gives more accurate
homographies at 1 px and takes about 1/45 of the time.

Made by Ronnan Alexander and Tigran Tumanyan for CPS 843 (Computer Vision).

# Setup and running

You need Python 3.12, git and about 5 GB of free space, on Linux/WSL or macOS. Run
every command from the project's root folder.

## 1. Create the environment

```
python3.12 -m venv .venv
source .venv/bin/activate
```

Run the `source` line again in every new terminal.

## 2. Install the packages

On Linux/WSL, run this first to avoid a large GPU download:

```
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

Then, on both systems:

```
pip install -r requirements.txt
```

On macOS, if the model download later fails with `CERTIFICATE_VERIFY_FAILED`:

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

This took just under an hour on a Ryzen 5 5600X. If it gets interrupted, continue with `python scripts/run_sweep.py --resume`.

## 6. Timing run

This measures the runtimes on 10 scenes, three times each. Close other apps first. It
took about 18 minutes on an M3 Mac.

```
python scripts/run_sweep.py --timing
```

## 7. Figures

```
python scripts/make_figures.py
```

This needs the dataset and the matches saved by a full sweep on Linux. The figures go in
`project_docs/figures/`.

## Output

Results are saved in `results/`, named by machine (`linux_x86_64` or `darwin_arm64`):

| File | Contents |
|---|---|
| `sweep_<machine>.csv` | Precision, match counts and runtime per image pair |
| `sweep_<machine>_homography.csv` | Homography error per pair |
| `sweep_<machine>_filters.csv` | SIFT/ORB ratio test comparison |
| `timing_<machine>.csv` | Repeated runtime measurements |
| `matches_*/` | Saved matches (not in git) |

## Credits

We used [OpenCV](https://opencv.org) for SIFT and ORB, and the authors'
[LightGlue code](https://github.com/cvg/LightGlue) for SuperPoint and LightGlue. The
SuperPoint weights are licensed for non-commercial research only.
