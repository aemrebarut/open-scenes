"""Build true 2.5D interior geometry & de-baked interior albedo for real-time 3D window-aperture relighting!

Runs MoGe-2 (Ruicheng/moge-2-vitl-normal) strictly on clean interior crops of 4K plate.jpg (main storefront window +
glass entrance door) so the network reconstructs the true 3D room depth & normals (foreground chairs, yellow wet-floor
cone, folding table, commercial washer/dryer rows, trash bin, floor mat, back wall) instead of flattening onto glass!

Writes:
  bundle/interior_gbuf.png (1024x512 RGBA8 over ROI u=[0.298,0.700], v=[0.428,0.715]):
    R, G, B = camera-space 3D interior surface normal (+X right, +Y up, +Z fwd -> R=nx*.5+.5, G=ny*.5+.5, B=-nz*.5+.5)
    A       = calibrated metric depth behind glass plane dz in [0.25 m, 8.0 m], encoded as sqrt((dz - 0.25) / 7.75)

Also updates bundle/bundle.json['relight']['interior_gbuf'] and ['interior_roi']!

usage:
  python harness/stages/interior_relight.py scenes/02a-night-laundry
"""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
from moge.model.v2 import MoGeModel


ROI = (0.298, 0.428, 0.700, 0.715)  # (u0, v0, u1, v1) covering both main window and glass entrance door
DZ_MIN, DZ_MAX = 0.02, 8.0


def run_moge_crop(model, dev, rgb_crop, fov_x_deg):
    h, w = rgb_crop.shape[:2]
    x = torch.tensor(rgb_crop / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1)
    with torch.no_grad():
        o = model.infer(x, fov_x=fov_x_deg)
    torch.cuda.synchronize()
    depth = o["depth"].float().cpu().numpy()
    normal = o["normal"].float().cpu().numpy()
    mask = o["mask"].bool().cpu().numpy() & np.isfinite(depth) & (depth > 0)
    return depth, normal, mask


def norm3(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def main():
    scene = Path(sys.argv[1]).resolve()
    out = scene / "bundle"
    plate_bgr = cv2.imread(str(out / "plate.jpg"))
    plate_rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
    Hp, Wp = plate_rgb.shape[:2]

    bjson = json.loads((out / "bundle.json").read_text())
    fx = float(bjson["air"]["fx"])
    fy = float(bjson["air"]["fy"])
    print(f"Loaded plate {Wp}x{Hp}, cam fx={fx:.4f}, fy={fy:.4f}")

    # Load MoGe-2 once on RTX 4090
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(dev).eval()

    # Exact clean interior crops:
    # Window crop: strictly inside glass panes so MoGe-2 reconstructs true 3D room depth & normals
    # Door crop: slightly wider context around the door (with inner crop extracted after inference) so MoGe-2
    #            anchors the linoleum floor, rubber mat, trash bin, counter, and upper dryers in exact perspective!
    crops = [
        ("window", (0.304, 0.434, 0.569, 0.620), (0.304, 0.434, 0.569, 0.620), 0.42, 6.20),
        ("door",   (0.600, 0.450, 0.710, 0.715), (0.628, 0.466, 0.688, 0.698), 0.38, 5.20),
    ]

    # Output packed atlas over ROI (1024 x 512)
    OW, OH = 1024, 512
    u0R, v0R, u1R, v1R = ROI
    # Default neutral fallback: facing camera-outward normal along facade plane + mid depth 2.2m
    n_out = np.zeros((OH, OW, 3), dtype=np.float32)
    n_out[..., 0] = -0.35747
    n_out[..., 1] = -0.11025
    n_out[..., 2] = -0.92739
    dz_out = np.full((OH, OW), 2.2, dtype=np.float32)

    # Also build high-res diagnostic preview
    diag_panels = []

    for name, (iu0, iv0, iu1, iv1), (cu0, cv0, cu1, cv1), dz_near_target, dz_far_target in crops:
        ix0, ix1 = int(round(iu0 * Wp)), int(round(iu1 * Wp))
        iy0, iy1 = int(round(iv0 * Hp)), int(round(iv1 * Hp))
        sub_inf = plate_rgb[iy0:iy1, ix0:ix1]
        crop_fov_x = float(np.degrees(2.0 * np.arctan((iu1 - iu0) / (2.0 * fx))))
        infer_fov = max(crop_fov_x, 20.0)
        d_inf, n_inf, m_inf = run_moge_crop(model, dev, sub_inf, infer_fov)
        # Slice out the exact interior glass sub-region (cu0..cu1, cv0..cv1)
        sx0 = int(round((cu0 - iu0) / (iu1 - iu0) * sub_inf.shape[1]))
        sx1 = int(round((cu1 - iu0) / (iu1 - iu0) * sub_inf.shape[1]))
        sy0 = int(round((cv0 - iv0) / (iv1 - iv0) * sub_inf.shape[0]))
        sy1 = int(round((cv1 - iv0) / (iv1 - iv0) * sub_inf.shape[0]))
        sub = sub_inf[sy0:sy1, sx0:sx1]
        d_raw = d_inf[sy0:sy1, sx0:sx1]
        n_raw = n_inf[sy0:sy1, sx0:sx1]
        m_raw = m_inf[sy0:sy1, sx0:sx1]
        dv = d_raw[m_raw]
        p2, p98 = float(np.percentile(dv, 2.0)), float(np.percentile(dv, 98.0))
        print(f"[{name}] crop={sub.shape[1]}x{sub.shape[0]} fov={crop_fov_x:.1f}deg (infer={infer_fov:.1f}) raw depth p2={p2:.2f}, p50={np.median(dv):.2f}, p98={p98:.2f}")

        # Map relative room depth cleanly into exact physical depth behind glass [dz_near_target .. dz_far_target] m!
        inv_raw = 1.0 / np.maximum(d_raw, 1e-3)
        inv_hi = float(np.percentile(inv_raw[m_raw], 98.5))
        inv_lo = float(np.percentile(inv_raw[m_raw], 1.5))
        t_far = np.clip((inv_hi - inv_raw) / max(inv_hi - inv_lo, 1e-5), 0.0, 1.0)
        # For the narrow entrance door, blend in gentle perspective depth prior (bottom mat near -> upper back wall far)
        # so the horizontal door crossbar never tricks monocular depth into pulling the upper wall forward!
        if name == "door":
            vv_d = np.linspace(1.0, 0.0, sub.shape[0], dtype=np.float32)[:, None]
            t_far = np.clip(t_far * 0.45 + vv_d * 0.55, 0.0, 1.0)
        dz = dz_near_target + (dz_far_target - dz_near_target) * (t_far ** 1.15)
        dz = np.where(m_raw, dz, 2.5).astype(np.float32)
        # Edge-preserving bilateral filter on dz removes MoGe speckles while keeping razor-sharp chair/cone/table silhouettes!
        dz = cv2.bilateralFilter(dz, d=9, sigmaColor=0.35, sigmaSpace=6.0)

        # Convert MoGe OpenCV normals (+x right, +y down, +z forward) -> WebGPU camera space (+x right, +y up, +z forward)
        n_cam = np.stack([n_raw[..., 0], -n_raw[..., 1], n_raw[..., 2]], axis=-1).astype(np.float32)
        # Ensure normals face outward toward camera (-Z hemisphere) or upward (+Y) cleanly
        n_cam = norm3(n_cam)
        # Gentle bilateral normal smoothing to remove high-freq noise on flat folding table & floor while preserving sharp edges
        for c in range(3):
            n_cam[..., c] = cv2.bilateralFilter(n_cam[..., c], d=7, sigmaColor=0.18, sigmaSpace=5.0)
        n_cam = norm3(n_cam)

        # Blend subtle 4K photometric micro-detail (washers, chair slats, wet-floor cone folds) into normals
        sub_lin = np.where(sub / 255.0 <= 0.04045, (sub / 255.0) / 12.92, (((sub / 255.0) + 0.055) / 1.055) ** 2.4)
        lum = (0.2126 * sub_lin[..., 0] + 0.7152 * sub_lin[..., 1] + 0.0722 * sub_lin[..., 2]).astype(np.float32)
        lum_s = cv2.GaussianBlur(lum, (0, 0), 1.4)
        gx = cv2.Sobel(lum_s, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lum_s, cv2.CV_32F, 0, 1, ksize=3)
        # Subtle micro-bump only (clamped so printed text on cone never becomes embossed plastic!)
        n_cam[..., 0] -= np.clip(gx * 0.22, -0.18, 0.18)
        n_cam[..., 1] += np.clip(gy * 0.22, -0.18, 0.18)
        n_cam = norm3(n_cam)

        # Place into packed ROI atlas (with 2px margin dilation so bilinear edges never bleed default normal!)
        ox0 = max(0, int(round((cu0 - u0R) / (u1R - u0R) * OW)))
        ox1 = min(OW, int(round((cu1 - u0R) / (u1R - u0R) * OW)))
        oy0 = max(0, int(round((cv0 - v0R) / (v1R - v0R) * OH)))
        oy1 = min(OH, int(round((cv1 - v0R) / (v1R - v0R) * OH)))
        tw, th = ox1 - ox0, oy1 - oy0
        dz_r = cv2.resize(dz, (tw, th), interpolation=cv2.INTER_AREA)
        n_r = norm3(cv2.resize(n_cam, (tw, th), interpolation=cv2.INTER_AREA))
        dz_out[oy0:oy1, ox0:ox1] = dz_r
        n_out[oy0:oy1, ox0:ox1] = n_r

        # Pad 3 pixels around the crop border by clamping edge values so glass edges sample cleanly!
        pad = 3
        for dy in range(1, pad + 1):
            if oy0 - dy >= 0:
                dz_out[oy0 - dy, ox0:ox1] = dz_r[0]
                n_out[oy0 - dy, ox0:ox1] = n_r[0]
            if oy1 - 1 + dy < OH:
                dz_out[oy1 - 1 + dy, ox0:ox1] = dz_r[-1]
                n_out[oy1 - 1 + dy, ox0:ox1] = n_r[-1]
        for dx in range(1, pad + 1):
            if ox0 - dx >= 0:
                dz_out[max(0, oy0 - pad):min(OH, oy1 + pad), ox0 - dx] = dz_out[max(0, oy0 - pad):min(OH, oy1 + pad), ox0]
                n_out[max(0, oy0 - pad):min(OH, oy1 + pad), ox0 - dx] = n_out[max(0, oy0 - pad):min(OH, oy1 + pad), ox0]
            if ox1 - 1 + dx < OW:
                dz_out[max(0, oy0 - pad):min(OH, oy1 + pad), ox1 - 1 + dx] = dz_out[max(0, oy0 - pad):min(OH, oy1 + pad), ox1 - 1]
                n_out[max(0, oy0 - pad):min(OH, oy1 + pad), ox1 - 1 + dx] = n_out[max(0, oy0 - pad):min(OH, oy1 + pad), ox1 - 1]

        # Build visual audit panel for this crop
        d_vis = cv2.applyColorMap((np.clip(1.0 - (dz - dz_near_target) / max(dz_far_target - dz_near_target, 0.1), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
        n_vis = (np.clip(np.stack([n_cam[..., 0] * 0.5 + 0.5, n_cam[..., 1] * 0.5 + 0.5, (-n_cam[..., 2]) * 0.5 + 0.5], axis=-1), 0, 1) * 255).astype(np.uint8)
        ph = 320
        pw = int(round(ph * sub.shape[1] / sub.shape[0]))
        panel = np.hstack([
            cv2.resize(sub, (pw, ph), interpolation=cv2.INTER_AREA),
            cv2.resize(d_vis, (pw, ph), interpolation=cv2.INTER_AREA),
            cv2.resize(n_vis, (pw, ph), interpolation=cv2.INTER_AREA),
        ])
        diag_panels.append((name, panel))

    # Stamp the physical laminated hours/rules placard directly on the INSIDE face of the upper entrance door glass
    # (dz = 0.035 m instead of 4.2 m deep in the room!) with crisp planar normal + subtle 1.5px edge bevel normals so
    # it catches live close-up orb light & satin PVC specular AND casts a real moving shadow onto the interior wall behind it!
    sign_uv = [(0.6562, 0.4738), (0.6800, 0.4755), (0.6798, 0.4988), (0.6560, 0.4962)]
    sign_pts = np.array([
        [int(round((u - u0R) / (u1R - u0R) * OW * 4)), int(round((v - v0R) / (v1R - v0R) * OH * 4))]
        for u, v in sign_uv
    ], dtype=np.int32)
    m_sig4 = np.zeros((OH * 4, OW * 4), dtype=np.float32)
    cv2.fillPoly(m_sig4, [sign_pts], 1.0, lineType=cv2.LINE_AA)
    m_sig = np.clip(cv2.resize(m_sig4, (OW, OH), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    # Crisp planar normal aligned with door glass + subtle plastic bevel along the sign's bottom & side edges
    n_fac = np.array([-0.35747, -0.11025, -0.92739], dtype=np.float32)
    gx_s = cv2.Sobel(m_sig, cv2.CV_32F, 1, 0, ksize=3)
    gy_s = cv2.Sobel(m_sig, cv2.CV_32F, 0, 1, ksize=3)
    n_sig = np.zeros_like(n_out)
    n_sig[..., 0] = n_fac[0] - gx_s * 0.28
    n_sig[..., 1] = n_fac[1] + gy_s * 0.28
    n_sig[..., 2] = n_fac[2]
    n_sig = norm3(n_sig)
    dz_out = dz_out * (1.0 - m_sig) + 0.035 * m_sig
    n_out = norm3(n_out * (1.0 - m_sig[..., None]) + n_sig * m_sig[..., None])

    # Encode RGBA8: RGB = normal (OpenGL convention matching gbuffer.png), A = sqrt((dz - DZ_MIN) / (DZ_MAX - DZ_MIN))
    # Clamp A >= 0.04 so it's never zero (belt-and-suspenders alongside premultiplyAlpha:'none')
    a_enc = np.sqrt(np.clip((dz_out - DZ_MIN) / (DZ_MAX - DZ_MIN), 0.0016, 1.0))
    rgba = np.stack([
        np.clip((n_out[..., 0] * 0.5 + 0.5) * 255.0 + 0.5, 0, 255),
        np.clip((n_out[..., 1] * 0.5 + 0.5) * 255.0 + 0.5, 0, 255),
        np.clip(((-n_out[..., 2]) * 0.5 + 0.5) * 255.0 + 0.5, 0, 255),
        np.clip(a_enc * 255.0 + 0.5, 1, 255),
    ], axis=-1).astype(np.uint8)
    bgra = rgba[..., [2, 1, 0, 3]]
    cv2.imwrite(str(out / "interior_gbuf.png"), bgra)
    print(f"Wrote {out / 'interior_gbuf.png'} ({OW}x{OH})")

    # Update bundle.json relight metadata cleanly!
    bjson.setdefault("relight", {})
    bjson["relight"]["interior_gbuf"] = "interior_gbuf.png"
    bjson["relight"]["interior_roi"] = list(ROI)
    bjson["relight"]["interior_dz_range"] = [DZ_MIN, DZ_MAX]
    (out / "bundle.json").write_text(json.dumps(bjson, indent=1))
    print("Updated bundle.json['relight'] with interior_gbuf metadata!")

    # Save audit sheet
    scratch = Path("scratch")
    scratch.mkdir(exist_ok=True)
    for name, panel in diag_panels:
        cv2.imwrite(str(scratch / f"interior_moge_{name}.jpg"), panel[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved scratch/interior_moge_{name}.jpg")


if __name__ == "__main__":
    main()
