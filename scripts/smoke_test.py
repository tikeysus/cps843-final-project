"""Smoke test: do SIFT, ORB and SuperPoint+LightGlue run on CPU, and is our
match-correctness metric sound?

Scoring uses the dataset's ground-truth homography H: a match (p0, p1) is
correct iff ||H @ p0 - p1|| < threshold px. This is the same metric the final
experiments will use, so validating it here validates the whole eval path.

Setup note: the python.org 3.12 framework build ships with no root CA bundle,
so torch.hub cannot fetch the SuperPoint/LightGlue weights. Run with
    SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())")
or the weight download dies with CERTIFICATE_VERIFY_FAILED.
"""
import time
import cv2
import numpy as np
import torch

ROOT = "/Users/tikeysus/Documents/school/CPS843/final_project/data/hpatches/hpatches-sequences-release"
THRESH = 3.0  # px; standard tolerance in the HPatches protocol


def load_pair(seq, idx=2):
	img0 = cv2.imread(f"{ROOT}/{seq}/1.ppm", cv2.IMREAD_GRAYSCALE)
	img1 = cv2.imread(f"{ROOT}/{seq}/{idx}.ppm", cv2.IMREAD_GRAYSCALE)
	H = np.loadtxt(f"{ROOT}/{seq}/H_1_{idx}")
	return img0, img1, H


def precision(pts0, pts1, H):
	"""Fraction of putative matches that land within THRESH px of truth."""
	if len(pts0) == 0:
		return 0.0, 0
	p = np.concatenate([pts0, np.ones((len(pts0), 1))], axis=1)  # homogeneous
	proj = (H @ p.T).T
	proj = proj[:, :2] / proj[:, 2:3]
	err = np.linalg.norm(proj - pts1, axis=1)
	return float((err < THRESH).mean()), int((err < THRESH).sum())


def run_classical(img0, img1, H, kind):
	det = cv2.SIFT_create(nfeatures=2048) if kind == "SIFT" else cv2.ORB_create(nfeatures=2048)
	t = time.perf_counter()
	k0, d0 = det.detectAndCompute(img0, None)
	k1, d1 = det.detectAndCompute(img1, None)
	norm = cv2.NORM_L2 if kind == "SIFT" else cv2.NORM_HAMMING
	# Lowe ratio test (0.8) — the standard filter for these descriptors.
	raw = cv2.BFMatcher(norm).knnMatch(d0, d1, k=2)
	good = [m for m, n in raw if m.distance < 0.8 * n.distance]
	dt = time.perf_counter() - t
	pts0 = np.array([k0[m.queryIdx].pt for m in good])
	pts1 = np.array([k1[m.trainIdx].pt for m in good])
	prec, ncorr = precision(pts0, pts1, H)
	return dt, len(good), ncorr, prec


def run_lightglue(img0, img1, H):
	from lightglue import LightGlue, SuperPoint
	from lightglue.utils import rbd
	ext = SuperPoint(max_num_keypoints=2048).eval()
	mat = LightGlue(features="superpoint").eval()
	to_t = lambda im: torch.from_numpy(im)[None, None].float() / 255.0
	t = time.perf_counter()
	with torch.inference_mode():
		f0 = ext.extract(to_t(img0))
		f1 = ext.extract(to_t(img1))
		out = mat({"image0": f0, "image1": f1})
	f0, f1, out = [rbd(x) for x in (f0, f1, out)]
	dt = time.perf_counter() - t
	m = out["matches"].numpy()
	pts0 = f0["keypoints"].numpy()[m[:, 0]]
	pts1 = f1["keypoints"].numpy()[m[:, 1]]
	prec, ncorr = precision(pts0, pts1, H)
	return dt, len(m), ncorr, prec


if __name__ == "__main__":
	print(f"torch {torch.__version__} | cv2 {cv2.__version__} | threads {torch.get_num_threads()}\n")
	for seq in ("v_abstract", "i_ajuntament"):
		img0, img1, H = load_pair(seq)
		print(f"--- {seq}  pair 1->2  ({img0.shape[1]}x{img0.shape[0]} px) ---")
		print(f"{'method':<22}{'time':>8}{'matches':>9}{'correct':>9}{'prec':>8}")
		for kind in ("SIFT", "ORB"):
			dt, n, c, p = run_classical(img0, img1, H, kind)
			print(f"{kind:<22}{dt:>7.2f}s{n:>9}{c:>9}{p:>8.1%}")
		dt, n, c, p = run_lightglue(img0, img1, H)
		print(f"{'SuperPoint+LightGlue':<22}{dt:>7.2f}s{n:>9}{c:>9}{p:>8.1%}")
		print()
