"""MoGe-2 probe: depth, normals, mask, FOV, coloured point cloud for one image."""
import json, sys, time, math
from pathlib import Path
import numpy as np, cv2, torch
import matplotlib
from moge.model.v2 import MoGeModel

scene = Path(sys.argv[1]); img_path, out = scene / "plate/plate.jpg", scene / "read"
out.mkdir(parents=True, exist_ok=True)
MODEL = "Ruicheng/moge-2-vitl-normal"
dev = torch.device("cuda:0")

t0 = time.time()
model = MoGeModel.from_pretrained(MODEL).to(dev).eval()
t_load = time.time() - t0

bgr = cv2.imread(str(img_path))
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
H, W = rgb.shape[:2]
x = torch.tensor(rgb / 255, dtype=torch.float32, device=dev).permute(2, 0, 1)
t0 = time.time()
with torch.no_grad():
    o = model.infer(x)
torch.cuda.synchronize()
t_inf = time.time() - t0
o = {k: v.float().cpu().numpy() if torch.is_tensor(v) else v for k, v in o.items()}
print("keys:", {k: getattr(v, "shape", v) for k, v in o.items()})

pts, depth, mask, K = o["points"], o["depth"], o["mask"].astype(bool), o["intrinsics"]
normal = o.get("normal")
valid = mask & np.isfinite(depth) & (depth > 0)

# FOV / focal (intrinsics are normalised: fx by width, fy by height)
fx, fy = float(K[0, 0]), float(K[1, 1])
fov_x = math.degrees(2 * math.atan(0.5 / fx))
fov_y = math.degrees(2 * math.atan(0.5 / fy))
f_px = fx * W
f35_h = fx * 36.0                                   # matching horizontal FOV on 36 mm wide frame
f35_d = f_px * 43.2666 / math.hypot(W, H)           # matching diagonal FOV (usual "35mm equiv")

# colourised depth: inverse depth, near = warm
d = depth[valid]
lo, hi = np.percentile(d, 0.5), np.percentile(d, 99.5)
inv = np.zeros_like(depth)
inv[valid] = (1 / np.clip(depth[valid], lo, hi) - 1 / hi) / (1 / lo - 1 / hi)
col = (matplotlib.colormaps["turbo"](inv)[..., :3] * 255).astype(np.uint8)
col[~valid] = 0
cv2.imwrite(str(out / "moge_depth.png"), cv2.cvtColor(col, cv2.COLOR_RGB2BGR))
cv2.imwrite(str(out / "moge_mask.png"), (mask * 255).astype(np.uint8))
if normal is not None:
    n = (normal * np.array([0.5, -0.5, -0.5], dtype=np.float32) + 0.5)
    n = (np.clip(n, 0, 1) * 255).astype(np.uint8)
    n[~valid] = 0
    cv2.imwrite(str(out / "moge_normal.png"), cv2.cvtColor(n, cv2.COLOR_RGB2BGR))

np.savez_compressed(out / "moge_raw.npz", points=pts.astype(np.float32), depth=depth.astype(np.float32),
                    mask=mask, intrinsics=K, normal=normal if normal is not None else np.zeros(0))

# coloured point cloud (binary ply)
P, C = pts[valid].astype("<f4"), rgb[valid]
rec = np.empty(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
rec["x"], rec["y"], rec["z"] = P.T
rec["r"], rec["g"], rec["b"] = C.T
with open(out / "moge_points.ply", "wb") as f:
    f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
             "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
    f.write(rec.tobytes())

def landmark(u, v, r=6):
    cx, cy = int(u * W), int(v * H)
    win = depth[cy - r:cy + r + 1, cx - r:cx + r + 1]; wv = valid[cy - r:cy + r + 1, cx - r:cx + r + 1]
    if wv.sum() == 0:
        return {"px": [cx, cy], "valid_frac": 0.0, "depth_m": None}
    s = win[wv]
    return {"px": [cx, cy], "valid_frac": round(float(wv.mean()), 3), "depth_m_median": round(float(np.median(s)), 2),
            "depth_m_min": round(float(s.min()), 2), "depth_m_max": round(float(s.max()), 2),
            "center_valid": bool(valid[cy, cx]), "center_depth_m": round(float(depth[cy, cx]), 2) if valid[cy, cx] else None}

LM = {"figure": (0.50, 0.60), "streetlamp_head": (0.48, 0.28), "lit_doorway": (0.62, 0.57), "far_house": (0.40, 0.40)}
res = {
    "model": MODEL, "image": [W, H], "load_s": round(t_load, 2), "infer_s": round(t_inf, 2),
    "fov_x_deg": round(fov_x, 2), "fov_y_deg": round(fov_y, 2), "focal_px": round(f_px, 1),
    "focal_35mm_equiv_horizontal_mm": round(f35_h, 1), "focal_35mm_equiv_diagonal_mm": round(f35_d, 1),
    "intrinsics_normalised": K.tolist(), "valid_fraction": round(float(valid.mean()), 4),
    "depth_m": {"min": round(float(d.min()), 2), "p1": round(float(np.percentile(d, 1)), 2),
                "median": round(float(np.median(d)), 2), "p99": round(float(np.percentile(d, 99)), 2),
                "max": round(float(d.max()), 2)},
    "landmarks_window_13px": {k: landmark(*v) for k, v in LM.items()},
    "n_points": int(len(P)),
}
(out / "moge_result.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
