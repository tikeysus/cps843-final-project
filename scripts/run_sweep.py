"""Full HPatches sweep: every method over all 580 image pairs, results to CSV.

One row per (sequence, pair, method). Rows are flushed as they are produced so
a crash or interrupt leaves usable partial results.

Differs from scripts/smoke_test.py in two ways that matter for the numbers:
the learned models are constructed once rather than per pair, and the timer
covers only detection/description/matching — not model construction or disk
I/O — so the reported times are comparable across methods.

Usage:
	python scripts/run_sweep.py [--limit N] [--out results/sweep.csv]
	HPATCHES_ROOT=/path/to/hpatches-sequences-release  # overrides default
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch

DEFAULT_ROOT = os.path.join(
	os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
	"data", "hpatches", "hpatches-sequences-release",
)
ROOT = os.environ.get("HPATCHES_ROOT", DEFAULT_ROOT)
THRESH = 3.0   # px tolerance for a correct match (HPatches protocol)
RATIO = 0.8    # Lowe ratio test; see note in README/STATUS re: ORB
NFEAT = 2048


def precision(pts0, pts1, H):
	"""Fraction of putative matches landing within THRESH px of ground truth."""
	if len(pts0) == 0:
		return 0.0, 0
	p = np.concatenate([pts0, np.ones((len(pts0), 1))], axis=1)
	proj = (H @ p.T).T
	proj = proj[:, :2] / proj[:, 2:3]
	err = np.linalg.norm(proj - pts1, axis=1)
	return float((err < THRESH).mean()), int((err < THRESH).sum())


def match_classical(det, norm, img0, img1):
	t = time.perf_counter()
	k0, d0 = det.detectAndCompute(img0, None)
	k1, d1 = det.detectAndCompute(img1, None)
	if d0 is None or d1 is None or len(k0) < 2 or len(k1) < 2:
		return time.perf_counter() - t, np.empty((0, 2)), np.empty((0, 2))
	raw = cv2.BFMatcher(norm).knnMatch(d0, d1, k=2)
	good = [m for m, n in (pair for pair in raw if len(pair) == 2)
	        if m.distance < RATIO * n.distance]
	dt = time.perf_counter() - t
	pts0 = np.array([k0[m.queryIdx].pt for m in good]) if good else np.empty((0, 2))
	pts1 = np.array([k1[m.trainIdx].pt for m in good]) if good else np.empty((0, 2))
	return dt, pts0, pts1


def match_lightglue(ext, mat, rbd, img0, img1):
	to_t = lambda im: torch.from_numpy(im)[None, None].float() / 255.0
	t = time.perf_counter()
	with torch.inference_mode():
		f0 = ext.extract(to_t(img0))
		f1 = ext.extract(to_t(img1))
		out = mat({"image0": f0, "image1": f1})
	dt = time.perf_counter() - t
	f0, f1, out = [rbd(x) for x in (f0, f1, out)]
	m = out["matches"].numpy()
	if len(m) == 0:
		return dt, np.empty((0, 2)), np.empty((0, 2))
	return dt, f0["keypoints"].numpy()[m[:, 0]], f1["keypoints"].numpy()[m[:, 1]]


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--limit", type=int, default=0, help="first N sequences only")
	ap.add_argument("--out", default="results/sweep.csv")
	args = ap.parse_args()

	if not os.path.isdir(ROOT):
		sys.exit(f"dataset not found at {ROOT} (set HPATCHES_ROOT)")

	from lightglue import LightGlue, SuperPoint
	from lightglue.utils import rbd

	# Constructed once: per-pair construction would reload weights every
	# iteration and make the reported timings meaningless.
	ext = SuperPoint(max_num_keypoints=NFEAT).eval()
	mat = LightGlue(features="superpoint").eval()
	sift = cv2.SIFT_create(nfeatures=NFEAT)
	orb = cv2.ORB_create(nfeatures=NFEAT)

	seqs = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))
	if args.limit:
		seqs = seqs[:args.limit]

	os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
	t_start = time.perf_counter()
	done = failed = 0

	with open(args.out, "w", newline="") as fh:
		w = csv.writer(fh)
		w.writerow(["sequence", "scene_type", "pair", "method", "width", "height",
		            "time_s", "n_matches", "n_correct", "precision"])
		for si, seq in enumerate(seqs, 1):
			stype = "illumination" if seq.startswith("i_") else "viewpoint"
			img0 = cv2.imread(f"{ROOT}/{seq}/1.ppm", cv2.IMREAD_GRAYSCALE)
			if img0 is None:
				print(f"[skip] {seq}: cannot read reference image", flush=True)
				continue
			for idx in range(2, 7):
				try:
					img1 = cv2.imread(f"{ROOT}/{seq}/{idx}.ppm", cv2.IMREAD_GRAYSCALE)
					H = np.loadtxt(f"{ROOT}/{seq}/H_1_{idx}")
					if img1 is None or H.shape != (3, 3):
						raise ValueError("missing image or malformed homography")
					for name, (dt, p0, p1) in (
						("SIFT", match_classical(sift, cv2.NORM_L2, img0, img1)),
						("ORB", match_classical(orb, cv2.NORM_HAMMING, img0, img1)),
						("SuperPoint+LightGlue", match_lightglue(ext, mat, rbd, img0, img1)),
					):
						prec, ncorr = precision(p0, p1, H)
						w.writerow([seq, stype, f"1-{idx}", name, img0.shape[1],
						            img0.shape[0], round(dt, 4), len(p0), ncorr,
						            round(prec, 4)])
					done += 1
				except Exception as e:  # keep going; one bad pair must not kill the sweep
					failed += 1
					print(f"[fail] {seq} 1-{idx}: {e}", flush=True)
				fh.flush()
			el = time.perf_counter() - t_start
			rate = el / si
			print(f"[{si}/{len(seqs)}] {seq:<18} elapsed {el/60:5.1f}m  "
			      f"eta {rate*(len(seqs)-si)/60:5.1f}m", flush=True)

	el = time.perf_counter() - t_start
	print(f"\ndone: {done} pairs ok, {failed} failed, {el/60:.1f} min -> {args.out}")


if __name__ == "__main__":
	main()
