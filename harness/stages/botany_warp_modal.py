"""NVIDIA Warp rod calibration for one botany candidate (run by botany_experiment_runner.py on one GPU).

  .venv/bin/python -I harness/stages/botany_warp_modal.py <exp_dir> [--device cuda:0|cpu]

Reads <exp_dir>/work/specimen.json (rods: rest polyline, length, wet mass, area, stiffness, damping, archetype) and,
for every rod of every archetype present (up to --max-rods per archetype), runs the same damped elastic rod as
scenes/03-forest-house/proxy/botany/sim_botany_warp.py (tapered EI, wet mass, quadratic drag, inextensible chain):
  1. settle under gravity          -> wet rest pose
  2. free ring-down (lateral kick) -> f1, f2 from the two largest spectral peaks, zeta1/zeta2 by fitting decaying
                                      sinusoids (least squares on the tip trace), not an assumed f2 = 2.85 f1
  3. steady 6.5 m/s gust           -> tip deflection and mode-1 shape at 12 stations
  4. 2.5 mm raindrop at the tip    -> peak kick, recoil time constant, and the full tip trace
Writes <exp_dir>/runtime/botany_modes.json (format of bundle/botany_modes.json, read by web/botany_webgpu.js) and
<exp_dir>/work/warp_traces.npz (drop + gust tip traces) so the judge can test the runtime's closed-form modal model
against the simulation it claims to reproduce.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import warp as wp

DROP_D_MM, DROP_V = 2.5, 7.4
DROP_J = 1000.0 * math.pi * (DROP_D_MM * 1e-3) ** 3 / 6.0 * DROP_V    # 6.05e-5 N s
CANON = ["lady_fern_frond", "sitka_sapling_bough", "sitka_overhang_bough", "molinia_tussock_blade"]


@wp.kernel
def step_rod(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), rest_dir: wp.array(dtype=wp.vec3),
             seg_len: float, stiffness: wp.array(dtype=float), mass: wp.array(dtype=float), gmass: wp.array(dtype=float),
             drag_area: wp.array(dtype=float), wind: wp.vec3, gz: float, damping: float, dt: float, n: int):
    i = wp.tid()
    if i == 0 or i >= n:
        return
    p = pos[i]; v = vel[i]; m = mass[i]
    v_rel = wind - v
    f_drag = 0.5 * 1.225 * 1.15 * drag_area[i] * wp.length(v_rel) * v_rel
    f_grav = wp.vec3(0.0, 0.0, gmass[i] * gz)
    p_prev = pos[i - 1]
    d_cur = p - p_prev
    len_cur = wp.max(wp.length(d_cur), 1e-5)
    t_ref = rest_dir[i]
    if i >= 2:
        t_ref = wp.normalize(t_ref * 0.35 + wp.normalize(pos[i - 1] - pos[i - 2]) * 0.65)
    f_bend = (p_prev + t_ref * seg_len - p) * stiffness[i]
    f_stretch = -(d_cur / len_cur) * (len_cur - seg_len) * (stiffness[i] * 35.0)
    f_child = wp.vec3(0.0, 0.0, 0.0)
    if i + 1 < n:
        d_next = pos[i + 1] - p
        ln = wp.max(wp.length(d_next), 1e-5)
        f_child = (d_next / ln) * (ln - seg_len) * (stiffness[i + 1] * 35.0)
    a = (f_grav + f_drag + f_bend + f_stretch + f_child) / m
    v_new = (v + a * dt) * wp.exp(-damping * dt)
    vel[i] = v_new
    pos[i] = p + v_new * dt


@wp.kernel
def inextensible(pos: wp.array(dtype=wp.vec3), seg_len: float, n: int):
    for i in range(1, n):
        d = pos[i] - pos[i - 1]
        pos[i] = pos[i - 1] + d * (seg_len / wp.max(wp.length(d), 1e-6))


def resample(points, n=12):
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1), s[-1]


def fit_two_modes(y, dt, f_guess):
    """Joint nonlinear least squares: y(t) = sum_k A_k exp(-z_k w_k t) sin(w_dk t + phi_k) + c, k = 1, 2, started
    from the two spectral peaks. Returns [(f1, z1), (f2, z2)] sorted by frequency and the fit's R^2."""
    from scipy.optimize import least_squares
    t = np.arange(len(y)) * dt
    amp = float(np.max(np.abs(y))) or 1e-6

    def model(p):
        out = np.full_like(t, p[8])
        for k in range(2):
            f, z, A, ph = p[4 * k:4 * k + 4]
            w = 2 * math.pi * f; wd = w * math.sqrt(max(1 - z * z, 1e-4))
            out += A * np.exp(-z * w * t) * np.sin(wd * t + ph)
        return out

    best = None
    for z0 in (0.05, 0.2, 0.5):
        p0 = [f_guess[0], z0, amp, 0.0, f_guess[1], z0, amp * 0.2, 0.0, 0.0]
        lo = [0.02, 0.003, -10 * amp, -math.pi, 0.05, 0.003, -10 * amp, -math.pi, -amp]
        hi = [50.0, 0.98, 10 * amp, math.pi, 80.0, 0.98, 10 * amp, math.pi, amp]
        p0 = [min(max(v, l + 1e-9), h - 1e-9) for v, l, h in zip(p0, lo, hi)]
        r = least_squares(lambda p: model(p) - y, p0, bounds=(lo, hi), max_nfev=4000)
        if best is None or r.cost < best.cost: best = r
    p = best.x
    r2 = 1 - float(np.sum((model(p) - y) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-18)
    modes = sorted([(float(p[0]), float(p[1])), (float(p[4]), float(p[5]))])
    return modes, r2


def simulate(r, device, dt=0.0005):
    N = 12
    rest, L = resample(r["points"], N)
    rest = rest - rest[0]
    seg = L / (N - 1)
    dirs = np.zeros((N, 3)); dirs[1:] = np.diff(rest, axis=0) / seg; dirs[0] = dirs[1]
    s = np.linspace(0, 1, N)
    wet_frac = r.get("wet_mass_frac", 0.3)
    stiff = r["k_base"] * ((1 - 0.82 * s) ** 2.1 + 0.04)
    dry = r["m_total_kg"] / (N - 1) * (1.3 - 0.7 * s)
    mass = dry * (1 + wet_frac)
    # The authored polyline is the plant as observed, i.e. already at equilibrium under its own dry weight
    # (prestressed rest state). Gravity therefore acts only on the water it carries: sag = extra rain load.
    gmass = dry * wet_frac
    area = r["area_m2"] / (N - 1) * np.sin(np.clip(s * math.pi, 0.15, math.pi))
    # lateral axis: horizontal, perpendicular to the rod's chord
    chord = rest[-1] - rest[0]; lat = np.cross(chord, [0, 0, 1.0])
    lat = lat / np.linalg.norm(lat) if np.linalg.norm(lat) > 1e-6 else np.array([0, 1.0, 0])

    def run(wind_fn, v0=None, dur=4.0, start=None):
        pos = wp.array((rest if start is None else start).astype(np.float32), dtype=wp.vec3, device=device)
        vel = wp.array((v0 if v0 is not None else np.zeros_like(rest)).astype(np.float32), dtype=wp.vec3, device=device)
        rd = wp.array(dirs.astype(np.float32), dtype=wp.vec3, device=device)
        k_w = wp.array(stiff.astype(np.float32), dtype=float, device=device)
        m_w = wp.array(mass.astype(np.float32), dtype=float, device=device)
        g_w = wp.array(gmass.astype(np.float32), dtype=float, device=device)
        a_w = wp.array(area.astype(np.float32), dtype=float, device=device)
        hist, stride = [], int(0.005 / dt)
        for k in range(int(dur / dt)):
            w = wind_fn(k * dt)
            wp.launch(step_rod, dim=N, inputs=[pos, vel, rd, seg, k_w, m_w, g_w, a_w, wp.vec3(*w), -9.81, r["damping"], dt, N], device=device)
            wp.launch(inextensible, dim=1, inputs=[pos, seg, N], device=device)
            if k % stride == 0: hist.append(pos.numpy().copy())
        return np.array(hist)

    calm = run(lambda t: (0, 0, 0), dur=3.0)
    eq = calm[-1]
    calm_eq = run(lambda t: (0, 0, 0), dur=1.5, start=eq)       # residual drift of the settled pose
    v0 = np.outer(0.06 * s ** 1.5, lat)        # small kick: stay in the linear regime the modal model assumes
    ring = run(lambda t: (0, 0, 0), v0=v0, dur=4.0, start=eq)
    y = (ring[:, -1] - ring[-1, -1]) @ lat
    dts = 0.005
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))); fr = np.fft.rfftfreq(len(y), dts); spec[0] = 0
    pk = [i for i in range(1, len(spec) - 1) if spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]]
    pk = sorted(pk, key=lambda i: -spec[i])[:2]
    guesses = sorted(fr[i] for i in pk) if len(pk) == 2 else [fr[pk[0]], fr[pk[0]] * 2.8]
    ((f1, z1), (f2, z2)), r2 = fit_two_modes(y.copy(), dts, guesses)
    gw = 6.5 * lat
    gust = run(lambda t: tuple(gw * min(1.0, t / 0.35)), dur=3.0, start=eq)
    disp = (gust[-1] - eq) @ lat
    tip = float(abs(disp[-1])); shape = np.abs(disp) / max(tip, 1e-6)
    vd = np.zeros_like(rest); vd[-2, 2] = -0.4 * DROP_J / mass[-2]; vd[-1, 2] = -0.6 * DROP_J / mass[-1]
    drop = run(lambda t: (0, 0, 0), v0=vd, dur=1.5, start=eq)
    dz = (drop[:, -1, 2] - eq[-1, 2]) - (calm_eq[:len(drop), -1, 2] - eq[-1, 2])
    pk_i = int(np.argmax(np.abs(dz)))
    env = np.abs(dz[pk_i:]); tau = next((i * dts for i, e in enumerate(env) if e < env[0] / math.e), len(env) * dts)
    return {"length_m": round(float(L), 4), "f1_hz": round(f1, 4), "f2_hz": round(f2, 4), "zeta1": round(z1, 4), "zeta2": round(z2, 4),
            "gust_6p5ms_tip_m": round(tip, 5), "gravity_wet_sag_m": round(float(np.linalg.norm(rest[-1] - eq[-1])), 4),
            "raindrop_2p5mm_kick_mm": round(float(abs(dz[pk_i]) * 1000), 3), "raindrop_recoil_tau_s": round(float(tau), 4),
            "raindrop_peak_ms": round(pk_i * dts * 1000, 1), "mode1_profile_12": [round(float(x), 4) for x in shape],
            "wet_mass_frac": wet_frac, "fit_r2": round(r2, 4)}, {"drop_tip_z": dz.astype(np.float32), "gust_tip_lat": ((gust[:, -1] - eq[-1]) @ lat).astype(np.float32),
                                         "ring_tip_lat": y.astype(np.float32)}


def main():
    exp = Path(sys.argv[1])
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else ("cuda:0" if wp.is_cuda_available() else "cpu")
    max_rods = int(sys.argv[sys.argv.index("--max-rods") + 1]) if "--max-rods" in sys.argv else 3
    wp.init()
    spec = json.loads((exp / "work/specimen.json").read_text())
    t0 = time.time()
    by_arch = {}
    for r in spec["rods"]: by_arch.setdefault(r["archetype"], []).append(r)
    arch_out, traces = {}, {}
    for name, rods in by_arch.items():
        # longest rods first: they dominate the visible motion
        rods = sorted(rods, key=lambda r: -r["length_m"])[:max_rods]
        res = [simulate(r, device) for r in rods]
        keys = [k for k in res[0][0] if isinstance(res[0][0][k], float)]
        a = {k: round(float(np.median([x[0][k] for x in res])), 5) for k in keys}
        a["mode1_profile_12"] = res[0][0]["mode1_profile_12"]; a["wet_mass_frac"] = res[0][0]["wet_mass_frac"]
        a["n_rods_simulated"] = len(res); a["per_rod"] = [x[0] for x in res]
        arch_out[name] = a
        for k, v in res[0][1].items(): traces[f"{name}:{k}"] = v
    # the runtime reads four canonical archetypes; fill absent ones from the scene's bundle calibration
    bundle = Path(spec.get("scene_dir", "scenes/03-forest-house")) / "bundle/botany_modes.json"
    base = json.loads(bundle.read_text())["archetypes"] if bundle.exists() else {}
    alias = {"bracken_frond": "lady_fern_frond", "moss_cushion": "molinia_tussock_blade"}
    out_arch = dict(base)
    for name, a in arch_out.items(): out_arch[alias.get(name, name)] = a
    out = {"solver": f"nvidia-warp-{wp.config.version}-elastic-rod", "device": device, "raindrop_cal_mm": DROP_D_MM, "raindrop_v_ms": DROP_V,
           "gust_cal_ms": 6.5, "archetypes": out_arch, "simulated": sorted(arch_out), "sim_s": round(time.time() - t0, 2)}
    (exp / "runtime").mkdir(exist_ok=True)
    (exp / "runtime/botany_modes.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(exp / "work/warp_traces.npz", dt=np.float32(0.005), **traces)
    print("RESULT", json.dumps({k: {kk: arch_out[k][kk] for kk in ("f1_hz", "f2_hz", "zeta1", "zeta2", "raindrop_2p5mm_kick_mm")} for k in arch_out}))


if __name__ == "__main__":
    main()
