Classical vs. Learned Feature Matching on CPU
CPS 843 Project Progress Report · Group 46
Members: Ronnan Alexander, Tigran Tumanyan

Roles: Tigran: SIFT and ORB pipelines, the experiment runner, CPU runtime benchmarking, and the
results breakdown. Ronnan: the SuperPoint + LightGlue pipeline, the homography error metric, and
match visualizations. Each of us writes the final-report sections for the half we built.

Problem and approach: Feature matching finds corresponding points between two images of the same
scene taken from different viewpoints or under different lighting. Panorama stitching and 3D
reconstruction depend on it. We compare the classical SIFT and ORB detectors (OpenCV) against
SuperPoint + LightGlue with its published pretrained weights, so nothing is trained.

Objectives: Most comparisons time these methods on a GPU; we run everything on laptop CPUs. We ask
(1) how each method's accuracy falls off as viewpoint and illumination changes get harder, and (2) what
each method costs per image pair on a CPU, and when the accuracy gain justifies that cost. The final
report will give accuracy and runtime tables by change type and difficulty, with match visualizations.

Methodology: HPatches has 116 sequences (57 illumination, 59 viewpoints). Each pairs a reference
image with five targets of increasing difficulty and a ground-truth homography, giving 580 pairs, all used
for evaluation. Images are loaded in grayscale. SIFT and ORB run at native resolution (512 to 3088 px),
while SuperPoint resizes to 1024 px on the long side. Every method keeps up to 2,048 features; SIFT and
ORB use brute-force matching with Lowe's ratio test (0.8), and LightGlue uses its defaults. Metrics:
match precision (a match is correct if the ground-truth homography maps it within 3 px), homography
error with RANSAC (planned), and time per pair for extraction and matching on an Apple M3, macOS
26.6.2 with 4 threads. Tools: Python 3.12, OpenCV 5.1, PyTorch 2.15, LightGlue (github.com/cvg/
LightGlue).

Status:The full sweep is done: all three methods on all 580 pairs. Still in progress are the homography
metric, a reproduction on a second laptop, and the figures. Precision below is averaged over pairs; runtime
is the median per pair.

Method

Precision, all

Illumination  Viewpoint

SIFT

ORB

SuperPoint +
LightGlue

0.68

0.66

0.81

0.67

0.66

0.84

0.69

0.66

0.78

Easiest
(1-2)

Hardest
(1-6)

Runtime

0.81

0.83

0.87

0.57

0.51

0.76

175 ms

51 ms

7.1 s

SuperPoint + LightGlue is the most precise, and its lead grows on harder pairs, especially under
illumination changes. On a CPU it is about 40 times slower than SIFT and 140 times slower than ORB.
Because it works at 1024 px while SIFT and ORB use full resolution, this runtime comparison is not yet
at matched resolution; we will correct that before the final report.

Timeline: Dec 5: homography metric and second-machine run. Dec 8: runtime breakdown, matched-
resolution comparison, final tables. Dec 10: figures. Dec 12: IEEE draft. Dec 14: final report.

