"""Run every method on HPatches and save per-pair results and matches.

	python scripts/run_sweep.py --limit 3   # quick test: 3 scenes of each type
	python scripts/run_sweep.py             # full run, all 580 pairs
	python scripts/run_sweep.py --resume    # continue an interrupted run
	python scripts/run_sweep.py --timing    # runtime table: 10 scenes x 3 repeats

Outputs, where <name> is test_, sweep_ or timing_ plus the machine type:
	results/<name>.csv        one row per (pair, method, setup, repeat)
	results/<name>.json       settings, package versions and CPU
	results/matches_<name>/   matched points, read by scripts/evaluate.py
	                          (not written by --timing)

Timers cover detection, description and matching only, not model construction,
disk I/O or the shared resize. The two setups are described in matching.py;
width/height are the images handed to the method. Set HPATCHES_ROOT to use another dataset path.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version

import cv2
import numpy as np
import torch

import matching as M

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MACHINE = f"{platform.system()}_{platform.machine()}".lower()  # e.g. darwin_arm64
PAIRS = range(2, 7)
FIELDS = ["sequence", "scene_type", "pair", "method", "setup", "repeat",
          "width0", "height0", "width1", "height1", "n_kpts0", "n_kpts1",
          "time_extract_s", "time_match_s", "time_s", "stop_layer",
          "n_matches", "n_correct", "precision"]


def cpu_name():
	try:
		if platform.system() == "Darwin":
			return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
		with open("/proc/cpuinfo") as fh:
			return next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
	except (OSError, StopIteration, subprocess.CalledProcessError):
		return platform.processor() or "unknown"


def git_state():
	"""Current commit, marked when the code has uncommitted changes."""
	git = lambda *a: subprocess.check_output(["git", "-C", REPO, *a], text=True).strip()
	try:
		return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain", "scripts") else "")
	except (OSError, subprocess.CalledProcessError):
		return "unknown"


def pick_scenes(seqs, n, spread):
	"""n scenes of each type: the first n, or n evenly spaced ones."""
	out = []
	for prefix in ("i_", "v_"):
		s = [q for q in seqs if q.startswith(prefix)]
		if spread and len(s) > n:
			s = [s[i] for i in np.linspace(0, len(s) - 1, n).round().astype(int)]
		out += s[:n]
	return out


def run_scene(seq, configs, repeats):
	"""All rows and matches for one scene, plus the number of failed pairs."""
	rows, saved, failed = [], {}, 0
	for idx in PAIRS:
		try:
			pair = M.load_pair(seq, idx)
			prows, psaved = [], {f"{idx}|H": pair["H"],
			                     f"{idx}|size0": np.array(pair["matched"][0].shape[::-1])}
			for rep in range(repeats):
				for method, setup, matcher in configs:
					r = M.run_config(matcher, setup, pair)
					keep = r["keep"]
					prec, ncorr = M.precision(r["pts0"][keep], r["pts1"][keep], pair["H"])
					(h0, w0), (h1, w1) = (im.shape for im in pair[setup])
					prows.append([
						seq, "illumination" if seq.startswith("i_") else "viewpoint",
						f"1-{idx}", method, setup, rep, w0, h0, w1, h1,
						r["n_kpts0"], r["n_kpts1"], round(r["t_extract"], 5),
						round(r["t_match"], 5), round(r["t_extract"] + r["t_match"], 5),
						r["stop_layer"], int(keep.sum()), ncorr, round(prec, 4)])
					for k in ("pts0", "pts1", "keep", "ratio", "mutual"):
						if k in r:
							psaved[f"{idx}|{method}|{setup}|{k}"] = r[k]
			rows += prows
			saved.update(psaved)
		except Exception as e:  # one bad pair must not kill the sweep
			failed += 1
			print(f"[fail] {seq} 1-{idx}: {type(e).__name__}: {e}", flush=True)
	return rows, saved, failed


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	mode = ap.add_mutually_exclusive_group()
	mode.add_argument("--limit", type=int, default=0, help="quick test: first N scenes of each type")
	mode.add_argument("--timing", action="store_true", help="5 scenes of each type, 3 repeats")
	ap.add_argument("--name", help="output name (default: <mode>_<machine>)")
	ap.add_argument("--threads", type=int, default=4, help="CPU threads for OpenCV and PyTorch")
	again = ap.add_mutually_exclusive_group()
	again.add_argument("--resume", action="store_true", help="keep finished scenes, run the rest")
	again.add_argument("--force", action="store_true", help="overwrite existing results")
	args = ap.parse_args()

	if not os.path.isdir(M.ROOT):
		sys.exit(f"dataset not found at {M.ROOT} (set HPATCHES_ROOT)")
	seqs = sorted(d for d in os.listdir(M.ROOT) if d.startswith(("i_", "v_")))
	repeats = 1
	if args.limit:
		seqs = pick_scenes(seqs, args.limit, spread=False)
	elif args.timing:
		seqs, repeats = pick_scenes(seqs, 5, spread=True), 3
	if not seqs:
		sys.exit(f"no scenes found in {M.ROOT}")

	kind = "test" if args.limit else "timing" if args.timing else "sweep"
	name = args.name or f"{kind}_{MACHINE}"
	base = os.path.join(REPO, "results", name)
	csv_path, json_path = base + ".csv", base + ".json"
	match_dir = None if args.timing else os.path.join(REPO, "results", f"matches_{name}")

	meta = {
		"settings": {"max_size": M.MAX_SIZE, "thresh_px": M.THRESH, "ratio": M.RATIO,
		             "max_features": M.NFEAT, "threads": args.threads, "repeats": repeats,
		             "scenes": len(seqs)},
		"versions": {"python": platform.python_version(), "opencv": cv2.__version__,
		             "torch": torch.__version__, "numpy": np.__version__,
		             "lightglue": version("lightglue")},
		"cpu": cpu_name(), "platform": platform.platform(), "commit": git_state(),
	}

	# Default quick-test output is disposable; nothing else may be clobbered.
	disposable = kind == "test" and not args.name
	done_rows = []
	if os.path.exists(csv_path):
		if args.resume:
			if not os.path.exists(json_path):
				sys.exit(f"cannot resume: {json_path} is missing")
			with open(json_path) as fh:
				old = json.load(fh)
			for k in ("settings", "versions", "cpu"):
				if old[k] != meta[k]:
					sys.exit(f"cannot resume: {k} changed\n  was {old[k]}\n  now {meta[k]}")
			if old["commit"] != meta["commit"]:
				print(f"[warn] code version changed since this run began: {old['commit']} -> {meta['commit']}")
				meta["commit"] = f"{old['commit']}, resumed at {meta['commit']}"
			with open(csv_path, newline="") as fh:
				done_rows = list(csv.reader(fh))[1:]
		elif not (disposable or args.force):
			sys.exit(f"{csv_path} already exists (use --resume, --force or another --name)")

	cv2.setNumThreads(args.threads)
	torch.set_num_threads(args.threads)
	configs = M.build_configs()

	# A scene counts as finished only if every row and its matches are on disk.
	expected = len(PAIRS) * len(configs) * repeats
	count = {}
	for r in done_rows:
		count[r[0]] = count.get(r[0], 0) + 1
	finished = {s for s, n in count.items() if n == expected
	            and (match_dir is None or os.path.exists(os.path.join(match_dir, s + ".npz")))}
	todo = [s for s in seqs if s not in finished]
	if args.resume:
		print(f"resuming: {len(finished)} scenes done, {len(todo)} to go")

	os.makedirs(match_dir or os.path.dirname(base), exist_ok=True)
	if match_dir:
		for f in os.listdir(match_dir):  # leftovers from an older run of this name
			if f.endswith(".npz") and f[:-4] not in finished:
				os.remove(os.path.join(match_dir, f))
	with open(json_path, "w") as fh:
		json.dump(meta, fh, indent=1)
		fh.write("\n")
	tmp = csv_path + ".tmp"
	with open(tmp, "w", newline="") as fh:
		w = csv.writer(fh)
		w.writerow(FIELDS)
		w.writerows(r for r in done_rows if r[0] in finished)
	os.replace(tmp, csv_path)

	if todo:  # untimed warm-up, so start-up cost is not charged to the first pair
		pair = M.load_pair(todo[0], 2)
		for _, setup, matcher in configs:
			M.run_config(matcher, setup, pair)

	t_start, failed = time.perf_counter(), 0
	with open(csv_path, "a", newline="") as fh:
		w = csv.writer(fh)
		for i, seq in enumerate(todo, 1):
			rows, saved, bad = run_scene(seq, configs, repeats)
			failed += bad
			if match_dir:  # matches first: a scene with rows always has matches
				np.savez_compressed(os.path.join(match_dir, seq + ".npz"), **saved)
			w.writerows(rows)
			fh.flush()
			el = (time.perf_counter() - t_start) / 60
			print(f"[{i}/{len(todo)}] {seq:<18} elapsed {el:5.1f}m  eta {el / i * (len(todo) - i):5.1f}m", flush=True)

	print(f"\n{len(seqs) * len(PAIRS) - failed} pairs ok, {failed} failed -> {csv_path}")
	if match_dir:
		print(f"next: python scripts/evaluate.py {name}")
	if failed:
		sys.exit("some pairs failed; fix the cause, then use --resume to redo those scenes")


if __name__ == "__main__":
	main()
