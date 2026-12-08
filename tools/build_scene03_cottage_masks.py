from pathlib import Path
#!/usr/bin/env python3
"""
Builds:
  1. scenes/03-forest-house/plate/plate_clean_deep_nolight.jpg
     Removes the baked warm yellow/orange diffusion glow from the W2 door transom & its timber sill/door spill
     while preserving 100% of every real wood-grain pixel around it.
  2. scenes/03-forest-house/terrain/hero_assets/cottage_window_portal_mask.png
     Razor-sharp 4x supersampled anti-aliased window aperture mask (2752x1536) computed strictly from
     cottage_architecture.json 3D window openings (W1, W2, W3La, W3Lb, W3R, W4) so the WebGPU shader
     punches pixel-exact transparent portals directly into the live 3D interior & transparent glass!
"""
import json, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def main():
    with open("scenes/03-forest-house/terrain/terrain_meta.json") as f:
        meta = json.load(f)
    with open("scenes/03-forest-house/terrain/cottage_architecture.json") as f:
        arch = json.load(f)

    cam = meta["camera"]
    R_w2c = np.array(cam["R_c2w"], dtype=np.float64).T
    fx, fy, cx, cy = float(cam["fx"]), float(cam["fy"]), float(cam["cx"]), float(cam["cy"])

    plate_img = Image.open("scenes/03-forest-house/plate/plate_clean_deep.jpg").convert("RGB")
    W, H = plate_img.size
    pa = np.asarray(plate_img, dtype=np.float32)

    def world_to_px(p, scale=1.0):
        pc = R_w2c @ np.array(p, dtype=np.float64)
        u = fx * pc[0] / pc[2] + cx
        v = cy - fy * pc[1] / pc[2]
        return (u * W * scale, v * H * scale)

    # 1. Build 4x supersampled anti-aliased dual-channel portal mask for ALL 6 calibrated 3D windows!
    #    R channel: Exact window openings (used to cut out the plate AND clip interior_fs + glass_fs)
    #    G channel: Exact window openings + W2 overhanging drip sill (used to clip frame_fs in Plate mode
    #               so ZERO recessed back-jamb pixels ever poke out onto the photographic stone or steel walls!)
    S = 4
    mask_r_hi = Image.new("L", (W * S, H * S), 0)
    mask_g_hi = Image.new("L", (W * S, H * S), 0)
    draw_r = ImageDraw.Draw(mask_r_hi)
    draw_g = ImageDraw.Draw(mask_g_hi)

    for ws in arch["windows"]:
        cw = [np.array(c, dtype=np.float64) for c in ws["corners_w"]] # [TL, TR, BR, BL]
        ctr = 0.25 * (cw[0] + cw[1] + cw[2] + cw[3])
        inset_r = 0.012 if ws["name"] != "W2" else 0.018
        poly_r = [world_to_px(c * (1.0 - inset_r) + ctr * inset_r, S) for c in cw]
        draw_r.polygon(poly_r, fill=255)
        draw_g.polygon([world_to_px(c, S) for c in cw], fill=255)
        # Allow W2's overhanging wooden drip sill in G channel so it catches real warm Porch Lamp spill!
        if ws["name"] == "W2":
            orig = np.array(ws["origin"], dtype=np.float64)
            ud = np.array(ws["u_wall"], dtype=np.float64)
            vd = np.array(ws["v_wall"], dtype=np.float64)
            no = np.array(ws["n_wall"], dtype=np.float64)
            s0, s1, zb = ws["s0"], ws["s1"], ws["z_bot"]
            sill_c = [
                orig + ud * (s0 - 0.030) + vd * (zb + 0.020) + no * 0.060,
                orig + ud * (s1 + 0.030) + vd * (zb + 0.020) + no * 0.060,
                orig + ud * (s1 + 0.030) + vd * (zb - 0.036) + no * 0.060,
                orig + ud * (s0 - 0.030) + vd * (zb - 0.036) + no * 0.060,
            ]
            draw_g.polygon([world_to_px(c, S) for c in sill_c], fill=255)

    mask_r = mask_r_hi.resize((W, H), Image.LANCZOS)
    mask_g = mask_g_hi.resize((W, H), Image.LANCZOS)
    mask_b = Image.new("L", (W, H), 0)
    mask_rgb = Image.merge("RGB", (mask_r, mask_g, mask_b))
    mask_path = "scenes/03-forest-house/terrain/hero_assets/cottage_window_portal_mask.png"
    mask_rgb.save(mask_path)
    mask_img = mask_r
    print(f"Saved 4x-AA dual-channel window portal mask -> {mask_path} ({W}x{H})")

    # 2. Neutralize baked warm orange diffusion spill around W2 door transom & sill in plate_clean_deep.jpg!
    #    Look at 03_zoom_W1_W2_stone_and_transom.png:
    #    The warm orange glow spills ONLY on the W2 wooden sill & top 4cm of the timber door directly below W2
    #    (u in [0.615, 0.639], v in [0.610, 0.652]).
    #    Adjacent unlit dark creosote door planks (u in [0.613, 0.619], v in [0.640, 0.680]) have neutral-cool
    #    hue ratio R:G:B ≈ 0.96 : 0.94 : 1.00.
    #    By smoothly removing the warm R & G excess above B (and matching the cool-neutral dark timber luminance
    #    right on the glowing sill!), ZERO baked glow remains while 100% of wood texture/grain stays razor sharp!
    out = pa.copy()
    yy, xx = np.mgrid[0:H, 0:W]
    uu = xx / float(W)
    vv = yy / float(H)

    # Smooth spatial mask covering W2 sill, outer frame, and upper door glow spill
    u_w = np.clip((uu - 0.6155) / 0.0035, 0.0, 1.0) * np.clip((0.6395 - uu) / 0.0035, 0.0, 1.0)
    v_w = np.clip((vv - 0.6095) / 0.0030, 0.0, 1.0) * np.clip((0.6540 - vv) / 0.0120, 0.0, 1.0)
    w_zone = u_w * v_w

    # Measure how warm (orange/yellow) each pixel is relative to its blue channel
    R, G, B = out[:, :, 0], out[:, :, 1], out[:, :, 2]
    warm_excess = np.clip((R - B * 1.02) / 18.0, 0.0, 1.0) * w_zone
    # Neutral damp timber color anchored to B (with slight natural dark wood warmth 1.01, 0.98, 1.00)
    # and darkening the artificially lit sill highlight proportionally to the warm light excess!
    lum_damp = 1.0 - 0.42 * warm_excess
    R_clean = np.minimum(R, B * 1.01 + 2.0) * lum_damp
    G_clean = np.minimum(G, B * 0.98 + 1.5) * lum_damp
    B_clean = B * lum_damp

    out[:, :, 0] = R * (1.0 - warm_excess) + R_clean * warm_excess
    out[:, :, 1] = G * (1.0 - warm_excess) + G_clean * warm_excess
    out[:, :, 2] = B * (1.0 - warm_excess) + B_clean * warm_excess

    # Also darken the baked bright interior glass pixels INSIDE W2 itself (already covered by portal=1,
    # but neutralizing them prevents any bilinear/mipmap warm orange fringe along the 1px AA border!)
    w2_m = (np.asarray(mask_img, dtype=np.float32) / 255.0) * w_zone
    out[:, :, 0] = out[:, :, 0] * (1.0 - w2_m) + 28.0 * w2_m
    out[:, :, 1] = out[:, :, 1] * (1.0 - w2_m) + 28.0 * w2_m
    out[:, :, 2] = out[:, :, 2] * (1.0 - w2_m) + 32.0 * w2_m

    nolight_path = "scenes/03-forest-house/plate/plate_clean_deep_nolight.jpg"
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(nolight_path, quality=96, subsampling=0)
    print(f"Saved clean lights-OFF plate -> {nolight_path}")

    # Save visual check crop of W2 before/after + portal mask overlay!
    BRAIN = str(Path(__file__).resolve().parents[1] / "scratch")
    study = f"{BRAIN}/cottage_study"
    x0, y0, x1, y1 = int(0.58*W), int(0.59*H), int(0.805*W), int(0.725*H)
    c_before = plate_img.crop((x0, y0, x1, y1))
    c_after  = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).crop((x0, y0, x1, y1))
    m_arr = np.asarray(mask_img.crop((x0, y0, x1, y1)), dtype=np.float32) / 255.0
    ov_arr = np.asarray(c_after, dtype=np.float32)
    ov_arr[:, :, 1] = np.clip(ov_arr[:, :, 1] * (1.0 - 0.55 * m_arr) + 255.0 * 0.55 * m_arr, 0, 255)
    c_ov = Image.fromarray(ov_arr.astype(np.uint8))

    cw, ch = c_before.size
    sheet = Image.new("RGB", (cw, ch * 3))
    sheet.paste(c_before, (0, 0))
    sheet.paste(c_after,  (0, ch))
    sheet.paste(c_ov,     (0, ch * 2))
    sheet.save(f"{study}/calib_03_nolight_and_portals.png")
    print(f"Saved check sheet -> {study}/calib_03_nolight_and_portals.png")

if __name__ == "__main__":
    main()
