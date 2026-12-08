"""How much periodic "diffusion dot" pattern an image carries, measured in a featureless patch of sky.
Prints the high-pass noise level and how far the strongest spatial frequency stands above the rest (a real
photograph's grain has no such peak). usage: pattern_check.py <image>... [--crop u v] (crop centre, default 0.35 0.08)"""
import sys, numpy as np, cv2
args = sys.argv[1:]; u, v = 0.35, 0.08
if "--crop" in args: i = args.index("--crop"); u, v = float(args[i + 1]), float(args[i + 2]); del args[i:i + 3]
for p in args:
    g = cv2.imread(p, 0).astype(np.float32) / 255
    H, W = g.shape; n = 256 if W > 1500 else 128
    y0, x0 = max(0, int(H * v) - n // 2), int(W * u) - n // 2
    c = g[y0:y0 + n, x0:x0 + n]
    hp = c - cv2.GaussianBlur(c, (0, 0), 3)
    F = np.abs(np.fft.fftshift(np.fft.fft2(hp * np.outer(np.hanning(n), np.hanning(n)))))
    yy, xx = np.mgrid[:n, :n] - n // 2; r = np.hypot(yy, xx); ok = r > n * 0.08
    py, px = np.unravel_index(np.where(ok, F, 0).argmax(), F.shape)
    print(f"{p:22s} {W}x{H}  noise_rms={hp.std() * 255:5.2f}/255  peak_over_median={F[ok].max() / np.median(F[ok]):6.1f}  period_px={n / np.hypot(py - n // 2, px - n // 2):.2f}")
