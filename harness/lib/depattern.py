"""Remove the periodic dot pattern an image model leaves (a few sharp peaks in the spectrum) without touching
anything else: each peak that stands well above its neighbourhood is pulled down to the neighbourhood's level.
Not a blur: detail at other frequencies is left as it is.  usage: depattern.py <in> <out> [strength k=4]"""
import sys, numpy as np, cv2
src, dst = sys.argv[1], sys.argv[2]; k = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
img = cv2.imread(src).astype(np.float32)
H, W = img.shape[:2]
yy, xx = np.mgrid[:H, :W]; r = np.hypot((yy - H // 2) / H, (xx - W // 2) / W)   # cycles per pixel
out = np.empty_like(img); n_peaks = 0
for c in range(3):
    F = np.fft.fftshift(np.fft.fft2(img[..., c])); mag = np.abs(F)
    logm = np.log1p(mag).astype(np.float32)
    bg = cv2.medianBlur(cv2.GaussianBlur(logm, (0, 0), 1), 5)
    for _ in range(3): bg = cv2.blur(bg, (41, 41))
    peak = (logm - bg > np.log(k)) & (r > 0.12)          # only fine patterns: periods under about 8 px
    peak = cv2.dilate(peak.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    gain = np.where(peak, np.minimum(1, np.expm1(bg) / np.maximum(mag, 1e-6)), 1)
    gain = cv2.GaussianBlur(gain.astype(np.float32), (0, 0), 0.7)
    out[..., c] = np.real(np.fft.ifft2(np.fft.ifftshift(F * gain))); n_peaks += int(peak.sum())
cv2.imwrite(dst, np.clip(out + 0.5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 97])
print(f"{src} -> {dst}: {n_peaks} spectrum cells pulled down ({n_peaks / (3 * H * W):.4%}), mean change {np.abs(out - img).mean():.2f}/255")
