"""Build the report figures from saved results.

	python scripts/make_figures.py

Writes PDF (for LaTeX) and PNG (preview) to project_docs/figures/. Needs the
full sweep, its saved matches and the dataset. The runtime figure uses the first
file that exists in TIMING; until the M3 timing run is there, the figure is
marked as a placeholder.
"""
import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import matching as M

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, OUT = os.path.join(REPO, "results"), os.path.join(REPO, "project_docs", "figures")
RUN = "sweep_linux_x86_64"                              # accuracy: full run
TIMING = ["timing_darwin_arm64.csv", RUN + ".csv"]      # runtime: M3, else placeholder

LG = "SuperPoint+LightGlue"
# Colour-blind-safe trio; marker shape repeats the identity for grayscale print.
STYLE = {"SIFT": ("#257de0", "o", "SIFT"), "ORB": ("#f47230", "s", "ORB"),
         LG: ("#00b894", "^", "SuperPoint + LightGlue")}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
OK, BAD = "#19b5fe", "#ff3b30"
COL, FULL = 3.5, 7.16  # IEEE column and page width, inches

plt.rcParams.update({
	"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
	"axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
	"legend.fontsize": 8, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.6,
	"axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
	"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
	"grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
	"pdf.fonttype": 42, "savefig.dpi": 300,
})


def read(name):
	with open(os.path.join(RES, name), newline="") as fh:
		return list(csv.DictReader(fh))


def save(fig, name):
	for ext in ("pdf", "png"):
		fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
	plt.close(fig)
	print("wrote", name)


def handles(**kw):
	return [Line2D([], [], color=c, marker=m, ms=5.5, mec="white", mew=0.6, lw=kw.get("lw", 1.6), label=l)
	        for c, m, l in STYLE.values()]


def under(rows, px):
	return 100 * np.mean([float(r["corner_error_px"]) < px for r in rows])


def difficulty(rows):
	rows = [r for r in rows if r["setup"] == "matched"]
	cols = [("Match precision (%)", lambda q: 100 * np.mean([float(r["precision"]) for r in q])),
	        ("Homography error < 1 px (% of pairs)", lambda q: under(q, 1)),
	        ("Homography error < 3 px (% of pairs)", lambda q: under(q, 3))]
	fig, ax = plt.subplots(2, 3, figsize=(FULL, 3.5), sharex=True, sharey=True)
	for i, scene in enumerate(("illumination", "viewpoint")):
		for j, (title, fn) in enumerate(cols):
			a = ax[i, j]
			for m, (c, mk, _) in STYLE.items():
				y = [fn([r for r in rows if r["method"] == m and r["scene_type"] == scene
				         and r["pair"] == f"1-{k}"]) for k in range(2, 7)]
				a.plot(range(2, 7), y, color=c, marker=mk, ms=5.5, mec="white", mew=0.6, lw=1.6, clip_on=False, zorder=3)
			a.set_ylim(0, 100)
			a.set_xticks(range(2, 7), [f"1–{k}" for k in range(2, 7)])
			a.grid(axis="x", visible=False)
			if i == 0:
				a.set_title(title)
			else:
				a.set_xlabel("Image pair (easiest to hardest)")
		ax[i, 0].set_ylabel(scene.capitalize())
	fig.legend(handles=handles(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
	fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2)
	save(fig, "fig_difficulty")


def runtime(rows):
	src = next(f for f in TIMING if os.path.exists(os.path.join(RES, f)))
	t = read(src)
	fig, ax = plt.subplots(1, 2, figsize=(COL, 2.15), sharex=True)
	stats = [("Match precision (%)", lambda q: 100 * np.mean([float(r["precision"]) for r in q])),
	         ("Error < 3 px (% of pairs)", lambda q: under(q, 3))]
	for a, (title, fn) in zip(ax, stats):
		for m, (c, mk, _) in STYLE.items():
			for setup in ("matched", "default"):
				pick = lambda rs: [r for r in rs if r["method"] == m and r["setup"] == setup]
				x = np.median([float(r["time_s"]) for r in pick(t)])
				a.plot(x, fn(pick(rows)), mk, ms=5, color=c, mec=c, mew=1.1, zorder=3,
				       mfc=c if setup == "matched" else "white")
		a.set_xscale("log")
		a.set_xlim(0.01, 12)
		a.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
		a.minorticks_off()
		a.set_ylim(50, 100)
		a.set_title(title)
		a.set_xlabel("Seconds per pair (log)")
	key = [Line2D([], [], ls="", marker=m, ms=5.5, color=c, label=l) for c, m, l in STYLE.values()]
	key += [Line2D([], [], ls="", marker="D", ms=4.5, color=MUTED, label="matched size"),
	        Line2D([], [], ls="", marker="D", ms=4.5, color=MUTED, mfc="white", label="default size")]
	fig.legend(handles=key, loc="upper center", ncol=3, frameon=False, fontsize=7,
	           bbox_to_anchor=(0.5, 1.02), handletextpad=0.2, columnspacing=1.0)
	fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=0.8)
	if src != TIMING[0]:
		fig.text(0.5, -0.04, "PLACEHOLDER RUNTIMES (not the M3)", ha="center", color=BAD, fontsize=9)
	save(fig, "fig_runtime")


def matches(rows):
	cases = [("v_graffiti", 5), ("v_bark", 6)]
	gap, n_show = 16, 60
	fig, ax = plt.subplots(len(cases), 3, figsize=(FULL, 2.7), gridspec_kw={"height_ratios": [1.19, 1]})
	for i, (seq, idx) in enumerate(cases):
		pair = M.load_pair(seq, idx)
		(im0, im1), H = pair["matched"], pair["H"]
		h = max(im0.shape[0], im1.shape[0])
		canvas = np.full((h, im0.shape[1] + gap + im1.shape[1]), 255, np.uint8)
		canvas[:im0.shape[0], :im0.shape[1]] = im0
		canvas[:im1.shape[0], im0.shape[1] + gap:] = im1
		with np.load(os.path.join(RES, f"matches_{RUN}", f"{seq}.npz")) as z:
			for j, (m, (_, _, label)) in enumerate(STYLE.items()):
				a = ax[i, j]
				a.imshow(canvas, cmap="gray", vmin=0, vmax=255, alpha=0.8)
				a.axis("off")
				p0, p1, keep = (z[f"{idx}|{m}|matched|{k}"] for k in ("pts0", "pts1", "keep"))
				p0, p1 = p0[keep], p1[keep]
				good = np.linalg.norm(M.project(H, p0) - p1, axis=1) < M.THRESH
				# A random sample keeps the correct/wrong mix representative.
				sel = np.random.default_rng(0).permutation(len(p0))[:n_show]
				for k in sorted(sel, key=lambda k: good[k]):
					x, y = [p0[k, 0], p1[k, 0] + im0.shape[1] + gap], [p0[k, 1], p1[k, 1]]
					a.plot(x, y, color=OK if good[k] else BAD, lw=0.55, alpha=0.9, marker="o", ms=1.3, mew=0)
				a.set_xlim(0, canvas.shape[1]); a.set_ylim(h, 0)
				r = next(r for r in rows if (r["sequence"], r["pair"], r["method"], r["setup"]) == (seq, f"1-{idx}", m, "matched"))
				e = float(r["corner_error_px"])
				# Past this the homography is simply wrong; the exact value means nothing.
				err = "homography failed (> 100 px)" if e > 100 else f"homography error {e:.1f} px"
				a.set_title((label + "\n" if i == 0 else "") + f"{good.sum()}/{len(good)} correct, {err}", fontsize=7.5)
	key = [Line2D([], [], color=c, lw=1.6, label=l) for c, l in ((OK, "correct (within 3 px)"), (BAD, "wrong"))]
	fig.legend(handles=key, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
	fig.subplots_adjust(left=0, right=1, top=0.87, bottom=0.08, wspace=0.03, hspace=0.2)
	save(fig, "fig_matches")


def pipeline():
	fig, a = plt.subplots(figsize=(FULL, 2.35))
	a.set_xlim(0, 100); a.set_ylim(0, 33); a.axis("off")

	def box(x, y, w, h, title, sub="", color="#8a8a8a"):
		a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=color, lw=1.2))
		a.text(x + w / 2, y + h / 2 + (1.5 if sub else 0), title, ha="center", va="center", fontsize=8, weight="bold")
		if sub:
			a.text(x + w / 2, y + h / 2 - 1.6, sub, ha="center", va="center", fontsize=7, color=MUTED, linespacing=1.05)

	def arrow(x0, y0, x1, y1):
		a.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=MUTED, shrinkA=0, shrinkB=0))

	for k, y in ((1, 19.5), (5, 6.5)):
		im = cv2.cvtColor(cv2.imread(f"{M.ROOT}/v_graffiti/{k}.ppm"), cv2.COLOR_BGR2RGB)
		a.imshow(im, extent=(0, 12, y, y + 8.5), aspect="auto", zorder=2)
	a.text(6, 29.3, "Reference", ha="center", fontsize=7.5); a.text(6, 4.2, "Target", ha="center", fontsize=7.5)
	a.set_xlim(0, 100); a.set_ylim(0, 33)
	arrow(12.8, 23.7, 16.5, 19); arrow(12.8, 10.8, 16.5, 14.5)
	box(17, 11.7, 15, 9.6, "Resize", "to ≤ 1024 px,\n$H$ scaled to match")
	rows = [(24, "SIFT", "SIFT", "128-D float"), (12.5, "ORB", "ORB", "256-bit binary"), (1, LG, "SuperPoint", "256-D learned")]
	for y, m, name, desc in rows:
		c = STYLE[m][0]
		arrow(32.5, 16.5, 37.5, y + 4)
		box(38, y, 15, 8, name, desc, c)
		arrow(53.5, y + 4, 57.5, y + 4)
		box(58, y, 17, 8, *(("LightGlue", "attention matcher") if m == LG else
		                  ("Nearest neighbour", ("$L_2$" if m == "SIFT" else "Hamming") + ", ratio < 0.8")), c)
		arrow(75.5, y + 4, 79.5, y + 4)
	# One panel, not three boxes: every method is scored on every metric.
	a.add_patch(FancyBboxPatch((80, 1), 20, 31, boxstyle="round,pad=0,rounding_size=0.8", fc="#f4f4f4", ec="#8a8a8a", lw=1.2))
	for y, t, d in ((28, "Match precision", "matches within 3 px"), (16.5, "Homography error", "RANSAC, corner distance"), (5, "Runtime", "extraction + matching")):
		a.text(90, y + 1.5, t, ha="center", va="center", fontsize=8, weight="bold")
		a.text(90, y - 1.6, d, ha="center", va="center", fontsize=7, color=MUTED)
	for x, t in ((45.5, "Keypoints and descriptors"), (66.5, "Matching"), (90, "Evaluation")):
		a.text(x, 33.6, t, ha="center", va="bottom", fontsize=7.5, color=MUTED)
	save(fig, "fig_pipeline")


if __name__ == "__main__":
	os.makedirs(OUT, exist_ok=True)
	data = read(RUN + "_homography.csv")
	pipeline()
	difficulty(data)
	runtime(data)
	matches(data)
