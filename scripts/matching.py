"""Shared matching code: image loading/resizing, the three methods, and scoring.

Every error in this project is measured in one frame per pair, the "eval frame":
both images shrunk so that their long side is at most MAX_SIZE px (smaller
images are left alone). The ground-truth homography is converted to that frame,
and so are keypoints found at other sizes, so a 3 px threshold means the same
thing everywhere.

Each method is run in two setups:
	matched  every method gets the identical eval-frame images
	default  every method gets the original images and its own defaults: SIFT and
	         ORB use full resolution, while SuperPoint resizes the long side to
	         1024 px, which also ENLARGES small images and helps it there
"""
import os
import time

import cv2
import numpy as np
import torch

DEFAULT_ROOT = os.path.join(
	os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
	"data", "hpatches", "hpatches-sequences-release",
)
ROOT = os.environ.get("HPATCHES_ROOT", DEFAULT_ROOT)
MAX_SIZE = 1024  # long-side cap in px; SuperPoint+LightGlue's default working size
THRESH = 3.0     # px in the eval frame, for a correct match
RATIO = 0.8      # Lowe ratio test for SIFT and ORB; scripts/evaluate.py tests others
NFEAT = 2048


def resize(img, max_size=MAX_SIZE):
	"""Shrink so the long side is max_size; never enlarge.

	Returns the image and the 3x3 matrix taking original to resized pixel
	coordinates. Pixel centres are at integer coordinates, as in cv2.resize,
	hence the half-pixel offsets.
	"""
	h, w = img.shape[:2]
	s = min(1.0, max_size / max(h, w))
	if s == 1.0:
		return img, np.eye(3)
	nw, nh = round(w * s), round(h * s)
	sx, sy = nw / w, nh / h
	S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])
	return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA), S


def project(H, pts):
	"""Apply a homography to an (N, 2) array of points."""
	pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
	p = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ H.T
	return p[:, :2] / p[:, 2:3]


def load_pair(seq, idx):
	"""Load reference image and target idx, original and eval-frame versions."""
	nat0 = cv2.imread(f"{ROOT}/{seq}/1.ppm", cv2.IMREAD_GRAYSCALE)
	nat1 = cv2.imread(f"{ROOT}/{seq}/{idx}.ppm", cv2.IMREAD_GRAYSCALE)
	H = np.loadtxt(f"{ROOT}/{seq}/H_1_{idx}")
	if nat0 is None or nat1 is None or H.shape != (3, 3):
		raise ValueError("missing image or malformed homography")
	img0, S0 = resize(nat0)
	img1, S1 = resize(nat1)
	# The images can have different sizes, so each side gets its own scaling.
	return {"default": (nat0, nat1), "matched": (img0, img1), "S": (S0, S1),
	        "H": S1 @ H @ np.linalg.inv(S0)}


def precision(pts0, pts1, H, thresh=THRESH):
	"""Fraction and number of matches within thresh px of the ground truth."""
	if len(pts0) == 0:
		return 0.0, 0
	ok = np.linalg.norm(project(H, pts0) - pts1, axis=1) < thresh
	return float(ok.mean()), int(ok.sum())


class Classical:
	"""SIFT or ORB with brute-force matching and Lowe's ratio test."""

	def __init__(self, kind):
		self.det = (cv2.SIFT_create if kind == "SIFT" else cv2.ORB_create)(nfeatures=NFEAT)
		self.bf = cv2.BFMatcher(cv2.NORM_L2 if kind == "SIFT" else cv2.NORM_HAMMING)

	def __call__(self, img0, img1, setup):
		t0 = time.perf_counter()
		k0, d0 = self.det.detectAndCompute(img0, None)
		k1, d1 = self.det.detectAndCompute(img1, None)
		t1 = time.perf_counter()
		out = {"n_kpts0": len(k0), "n_kpts1": len(k1), "stop_layer": ""}
		if len(k0) < 2 or len(k1) < 2:
			e = np.empty((0, 2), np.float32)
			return {**out, "pts0": e, "pts1": e, "ratio": np.empty(0, np.float32),
			        "mutual": np.empty(0, bool), "keep": np.empty(0, bool),
			        "t_extract": t1 - t0, "t_match": 0.0}
		knn = self.bf.knnMatch(d0, d1, k=2)
		keep = np.array([m.distance < RATIO * n.distance for m, n in knn])
		t2 = time.perf_counter()

		# Untimed: every nearest neighbour is kept along with its distance ratio
		# and cross-check result, so other filters can be tested without a rerun.
		back = {m.queryIdx: m.trainIdx for m in self.bf.match(d1, d0)}
		return {
			**out,
			"pts0": np.array([k0[m.queryIdx].pt for m, _ in knn], np.float32),
			"pts1": np.array([k1[m.trainIdx].pt for m, _ in knn], np.float32),
			# 0/0 (two exact duplicates) is ambiguous, so it gets ratio 1.
			"ratio": np.array([m.distance / n.distance if n.distance else 1.0
			                   for m, n in knn], np.float32),
			"mutual": np.array([back.get(m.trainIdx) == m.queryIdx for m, _ in knn]),
			"keep": keep, "t_extract": t1 - t0, "t_match": t2 - t1,
		}


class SuperPointLightGlue:
	"""Pretrained SuperPoint + LightGlue with default matcher settings."""

	def __init__(self):
		from lightglue import LightGlue, SuperPoint
		from lightglue.utils import rbd
		self.rbd = rbd
		self.ext = SuperPoint(max_num_keypoints=NFEAT).eval()
		self.mat = LightGlue(features="superpoint").eval()

	def __call__(self, img0, img1, setup):
		# Matched images are already sized, so switch off the built-in resize.
		kw = {"resize": None} if setup == "matched" else {}
		to_t = lambda im: torch.from_numpy(im)[None, None].float() / 255.0
		with torch.inference_mode():
			t0 = time.perf_counter()
			f0 = self.ext.extract(to_t(img0), **kw)
			f1 = self.ext.extract(to_t(img1), **kw)
			t1 = time.perf_counter()
			out = self.mat({"image0": f0, "image1": f1})
			t2 = time.perf_counter()
		k0, k1 = (self.rbd(f)["keypoints"].numpy() for f in (f0, f1))
		m = self.rbd(out)["matches"].numpy().reshape(-1, 2)
		return {"pts0": k0[m[:, 0]], "pts1": k1[m[:, 1]], "keep": np.ones(len(m), bool),
		        "n_kpts0": len(k0), "n_kpts1": len(k1), "stop_layer": int(out["stop"]),
		        "t_extract": t1 - t0, "t_match": t2 - t1}


def build_configs():
	"""(method name, setup, matcher) for every configuration compared."""
	methods = [("SIFT", Classical("SIFT")), ("ORB", Classical("ORB")),
	           ("SuperPoint+LightGlue", SuperPointLightGlue())]
	return [(name, setup, m) for setup in ("matched", "default") for name, m in methods]


def run_config(matcher, setup, pair):
	"""Run one matcher on one pair; returned points are in the eval frame."""
	res = matcher(*pair[setup], setup)
	if setup == "default":
		for k, S in zip(("pts0", "pts1"), pair["S"]):
			res[k] = project(S, res[k]).astype(np.float32)
	return res
