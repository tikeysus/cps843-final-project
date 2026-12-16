"""Quick check that all methods run and score sensibly on two easy pairs.

	python scripts/smoke_test.py

Weights download on first run. If that fails with CERTIFICATE_VERIFY_FAILED on
macOS, see the SSL_CERT_FILE note in requirements.txt.
"""
import cv2
import torch

import matching as M

if __name__ == "__main__":
	print(f"torch {torch.__version__} | cv2 {cv2.__version__}")
	configs = M.build_configs()
	for seq in ("v_abstract", "i_ajuntament"):
		pair = M.load_pair(seq, 2)
		print(f"\n--- {seq}  pair 1->2 ---")
		print(f"{'method':<22}{'setup':<9}{'input':<11}{'time':>8}{'matches':>9}{'correct':>9}{'prec':>8}")
		for method, setup, matcher in configs:
			r = M.run_config(matcher, setup, pair)
			keep = r["keep"]
			p, c = M.precision(r["pts0"][keep], r["pts1"][keep], pair["H"])
			h, w = pair[setup][0].shape
			print(f"{method:<22}{setup:<9}{f'{w}x{h}':<11}{r['t_extract'] + r['t_match']:>7.2f}s"
			      f"{keep.sum():>9}{c:>9}{p:>8.1%}")
