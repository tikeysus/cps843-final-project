"""Score saved matches: homography error and match-filter comparison.

	python scripts/evaluate.py                     # this machine's full sweep
	python scripts/evaluate.py test_linux_x86_64   # any other run, by name

Reads results/matches_<name>/ (no dataset or models needed) and writes
	results/<name>_homography.csv   one row per (pair, method, setup)
	results/<name>_filters.csv      SIFT/ORB under other ratio tests/cross-check

Homography error is the mean distance between the reference image's four
corners under the estimated and the ground-truth homography, in eval-frame
pixels. A failed estimate has infinite error, so it counts against a method
instead of being left out.
"""
import argparse
import csv
import os
import platform
import sys

import cv2
import numpy as np

from matching import RATIO, project, precision

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
MACHINE = f"{platform.system()}_{platform.machine()}".lower()
RANSAC_PX, RANSAC_ITERS, RANSAC_CONF = 3.0, 10000, 0.9999
LEVELS = (1, 3, 5)  # px
FILTERS = [(f"ratio<{r}", r, False) for r in (0.7, 0.75, 0.8, 0.85, 0.9)] + [
	("none", None, False), ("cross-check", None, True), (f"ratio<{RATIO}+cross-check", RATIO, True)]


def corner_error(pts0, pts1, H, size):
	"""(mean corner error, RANSAC inliers); error is inf if estimation fails."""
	if len(pts0) < 4:
		return float("inf"), 0
	cv2.setRNGSeed(0)  # same matches must always give the same estimate
	est, mask = cv2.findHomography(np.float64(pts0), np.float64(pts1), cv2.RANSAC,
	                               RANSAC_PX, maxIters=RANSAC_ITERS, confidence=RANSAC_CONF)
	if est is None:
		return float("inf"), 0
	w, h = size
	corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
	with np.errstate(all="ignore"):
		err = np.linalg.norm(project(est, corners) - project(H, corners), axis=1).mean()
	return (float(err) if np.isfinite(err) else float("inf")), int(mask.sum())


def rotation_scale(H, size):
	"""In-plane rotation (degrees) and zoom of H at the reference image's centre."""
	c = np.array(size) / 2
	o, x, y = project(H, np.array([c, c + [1, 0], c + [0, 1]]))
	J = np.array([x - o, y - o]).T
	rot = abs(np.degrees(np.arctan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1])))
	return float(rot), float(np.sqrt(abs(np.linalg.det(J))))


def summarise(rows):
	"""Mean precision, median correct matches, % of pairs under each level, median error."""
	err = np.array([r["corner_error_px"] for r in rows])
	return ([np.mean([r["precision"] for r in rows]), np.median([r["n_correct"] for r in rows])]
	        + [100 * (err < t).mean() for t in LEVELS] + [np.median(err), int(np.isinf(err).sum())])


def table(title, rows, keys):
	print(f"\n### {title}\n")
	print("| " + " | ".join([*keys, "pairs", "precision", "correct",
	                         *(f"H<{t}px %" for t in LEVELS), "median err", "failed"]) + " |")
	print("|" + "---|" * (len(keys) + 7))
	for g in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
		sub = [r for r in rows if tuple(r[k] for k in keys) == g]
		p, c, *acc, med, bad = summarise(sub)
		print("| " + " | ".join([*g, str(len(sub)), f"{p:.3f}", f"{c:.0f}",
		                         *(f"{a:.1f}" for a in acc), f"{med:.2f}", str(bad)]) + " |")


def write(path, rows):
	with open(path, "w", newline="") as fh:
		w = csv.DictWriter(fh, rows[0].keys())
		w.writeheader()
		w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("name", nargs="?", default=f"sweep_{MACHINE}", help="run name (default: %(default)s)")
	args = ap.parse_args()
	mdir = os.path.join(RESULTS, f"matches_{args.name}")
	if not os.path.isdir(mdir):
		sys.exit(f"no saved matches at {mdir}; run scripts/run_sweep.py first")

	main_rows, filter_rows, geometry = [], [], {}
	for f in sorted(os.listdir(mdir)):
		if not f.endswith(".npz"):
			continue
		with np.load(os.path.join(mdir, f)) as z:
			d = {k: z[k] for k in z.files}
		seq = f[:-4]
		for key in (k for k in d if k.endswith("|pts0")):
			idx, method, setup, _ = key.split("|")
			p0, p1, keep = (d[f"{idx}|{method}|{setup}|{k}"] for k in ("pts0", "pts1", "keep"))
			H, size = d[f"{idx}|H"], d[f"{idx}|size0"]

			geometry[seq, f"1-{idx}"] = rotation_scale(H, size)

			def score(sel):
				prec, ncorr = precision(p0[sel], p1[sel], H)
				err, inl = corner_error(p0[sel], p1[sel], H, size)
				return {"n_matches": int(sel.sum()), "n_correct": ncorr, "precision": prec,
				        "n_inliers": inl, "corner_error_px": err}

			info = {"sequence": seq, "scene_type": "illumination" if seq.startswith("i_") else "viewpoint",
			        "pair": f"1-{idx}", "method": method, "setup": setup}
			main_rows.append({**info, **score(keep)})
			if method in ("SIFT", "ORB") and setup == "matched":
				ratio, mutual = (d[f"{idx}|{method}|{setup}|{k}"] for k in ("ratio", "mutual"))
				for name, r, cross in FILTERS:
					sel = np.ones(len(p0), bool) if r is None else ratio < r
					filter_rows.append({**info, "filter": name, **score(sel & mutual if cross else sel)})
	if not main_rows:
		sys.exit(f"no matches found in {mdir}")

	base = os.path.join(RESULTS, args.name)
	write(base + "_homography.csv", main_rows)
	write(base + "_filters.csv", filter_rows)

	matched = [r for r in main_rows if r["setup"] == "matched"]
	table("All pairs", main_rows, ["setup", "method"])
	table("By change type (matched size)", matched, ["method", "scene_type"])
	table("By difficulty (matched size)", matched, ["method", "pair"])
	table("By change type and difficulty (matched size)", matched, ["method", "scene_type", "pair"])
	# Zoom counts in either direction: 0.4x and 2.5x are equally large changes.
	geo = []
	for r in matched:
		if r["scene_type"] == "viewpoint":
			rot, sc = geometry[r["sequence"], r["pair"]]
			zoom = max(sc, 1 / sc)
			geo.append({**r, "rotation": "over 45 deg" if rot > 45 else "up to 45 deg",
			            "zoom": "over 2x" if zoom > 2 else "up to 2x"})
	table("Viewpoint pairs by rotation and zoom (matched size)", sorted(geo, key=lambda r: (r["rotation"] != "up to 45 deg", r["zoom"] != "up to 2x")), ["rotation", "zoom", "method"])
	table("Match filters (matched size)", sorted(filter_rows, key=lambda r: r["method"] != "SIFT"), ["method", "filter"])
	print(f"\nwrote {base}_homography.csv and {base}_filters.csv")


if __name__ == "__main__":
	main()
