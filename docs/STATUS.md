# CPS 843 Final Project — Working Status

Internal working notes for the team. Not a deliverable. Last updated 2026-11-26.

## Deadlines

| Deliverable | Due | Weight | Format |
|---|---|---|---|
| Progress report | **Wed Dec 2, 12:00 noon** | 10 pts (10%) | Max **1 page, single-column**, PDF |
| Final report | Mon Dec 14, 11:59 PM | 20 pts (20%) | IEEE **double-column, 4–6 pages** (excl. refs) |

Both are one submission per group. The final report must carry a code link at the
end of the abstract, and both reports must declare each member's role.

## Project

**Topic:** hand-crafted vs. learned local feature matching, evaluated on CPU.

Given two images of the same scene under a viewpoint or illumination change,
match corresponding points. We compare the classical pipeline (SIFT, ORB —
detect/describe/nearest-neighbour with Lowe ratio test) against a learned one
(SuperPoint keypoints + LightGlue matcher).

**Research questions**
1. How much match precision do learned methods actually gain over classical ones?
2. Does that gain differ between viewpoint change and illumination change?
3. How does each degrade as the transformation gets more extreme?
4. What is the precision/runtime trade-off on commodity CPU hardware (no GPU)?

Q4 is the point of difference: most published comparisons assume a GPU. Early
numbers suggest classical methods are 30–130x faster for a ~10 pt precision loss.

**Why this topic:** no training required (all methods are algorithmic or
pretrained), so no GPU is needed and there is no risk of losing days to a failed
training run; ground truth ships with the dataset, so no annotation; the full
experiment re-runs in ~70 min, so late bug fixes are survivable.

## Dataset

**HPatches sequences release** (Balntas et al., CVPR 2017).

- 116 scenes: **59 viewpoint** (`v_*`) + **57 illumination** (`i_*`)
- 6 images per scene (`1.ppm` is the reference, `2`–`6` progressively harder)
- 5 ground-truth homographies per scene (`H_1_2` … `H_1_6`), plain-text 3x3
- 580 evaluable image pairs total
- Not tracked in git (1.3 GB); see `.gitignore`

**Provenance — read this before re-downloading.** The official host
`icvl.ee.ic.ac.uk` **no longer resolves in DNS** (Imperial retired it), so every
download script in every public repo pointing there is broken. We used the
Hugging Face mirror on the first author's own account:

    https://huggingface.co/datasets/vbalnt/hpatches  ->  hpatches-sequences-release.zip
    1,279,545,572 bytes
    sha256 99cf7e1ca167896eb4ca2fe3d903beff6566243a3c0c8e07a13a2596648ad670  (verified)

A second mirror (`honggyuAn/hpatches-sequences-release`) has identical byte
length but a different sha256 — probably a re-zip of the same images, but
unverified. Prefer the author's copy. Mention the mirror in the report's
experimental setup for reproducibility.

Extracted to `data/hpatches/hpatches-sequences-release/`.

## Environment

System `python3` is **3.14**, which PyTorch has no reliable wheels for. Use the
3.12 framework build.

    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv
    .venv/bin/python -m pip install numpy opencv-python torch torchvision matplotlib certifi
    .venv/bin/python -m pip install "git+https://github.com/cvg/LightGlue.git"

Verified: numpy 2.5.5, cv2 5.1.0, torch 2.15.0 (4 threads), lightglue OK.

**Gotcha:** the python.org framework build ships no root CA bundle, so
`torch.hub` fails to fetch pretrained weights with `CERTIFICATE_VERIFY_FAILED`.
Export the certifi bundle before any run that downloads weights:

    export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi;print(certifi.where())")

Run the smoke test:

    .venv/bin/python scripts/smoke_test.py

## Preliminary results

Pair 1→2 only, two sequences, 3 px correctness threshold.

| sequence | method | time | matches | correct | precision |
|---|---|---|---|---|---|
| v_abstract (1229x922) | SIFT | 0.22 s | 888 | 726 | 81.8% |
| v_abstract | ORB | 0.17 s | 874 | 788 | 90.2% |
| v_abstract | SuperPoint+LightGlue | 7.17 s | 1522 | 1393 | 91.5% |
| i_ajuntament (640x480) | SIFT | 0.05 s | 396 | 300 | 75.8% |
| i_ajuntament | ORB | 0.02 s | 953 | 833 | 87.4% |
| i_ajuntament | SuperPoint+LightGlue | 6.73 s | 924 | 909 | 98.4% |

**These are plumbing checks, not results.** Caveats:
- Pair 1→2 is the *easiest* pair in each sequence; two pairs is not a sample.
- **ORB outscoring SIFT is suspect.** We applied Lowe's 0.8 ratio test to ORB's
  binary (Hamming) descriptors, which is not standard and may flatter ORB by
  discarding its weak matches. Needs investigation; the chosen filter and
  threshold must be justified in the report.
- Only precision is measured so far. Matching *recall* / number of correct
  matches matters too, and homography-estimation error is the downstream metric
  the literature reports — neither is implemented yet.

## Open items

Settled:
- [x] **D2L group number: 46**
- [x] **Ronnan confirmed** the topic and the role split (2026-11-30). Split is:
      Tigran — classical pipeline (SIFT/ORB), sweep harness, runtime analysis;
      Ronnan — learned pipeline (SuperPoint+LightGlue), homography-estimation
      metric via RANSAC, qualitative figures. Writing split by the half each
      member built; both proofread.
- [x] Dataset root no longer hardcoded (`HPATCHES_ROOT`, repo-relative default)

Next technical steps:
- [~] Full sweep over all 580 pairs, results to CSV (`scripts/run_sweep.py`,
      running 2026-11-30, ~65 min)
- [ ] Break results out by `v_*` vs `i_*`, and by pair difficulty (1→2 … 1→6)
- [ ] Add homography-estimation error (RANSAC) as a second metric
- [ ] Revisit the ORB ratio-test decision
- [ ] Qualitative match-visualisation figure for the report
- [ ] Set up the report document (IEEE template for the final; plain
      single-column for the progress report)

## Testing

By agreement (2026-11-30) there are no unit tests: the precision metric was
validated against the smoke test, and this is experiment code on a short
deadline. Add coverage if and when something actually misbehaves.

## To cite

- Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 2004 (SIFT)
- Rublee et al., "ORB: An efficient alternative to SIFT or SURF", ICCV 2011
- DeTone et al., "SuperPoint: Self-Supervised Interest Point Detection and Description", CVPRW 2018
- Lindenberger et al., "LightGlue: Local Feature Matching at Light Speed", ICCV 2023
- Balntas et al., "HPatches: A benchmark and evaluation of handcrafted and learned local descriptors", CVPR 2017
- OpenCV, and the cvg/LightGlue reference implementation

Note: SuperPoint's released weights are under a non-commercial research licence.
Fine for coursework, but state it.
