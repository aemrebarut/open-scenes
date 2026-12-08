"""Botany experiment runner: many candidates, all GPUs, safe to stop and resume (runs on the GPU worker).

  .venv/bin/python -I harness/stages/botany_experiment_runner.py scenes/03-forest-house [options]
  (from this machine: harness/scene botany-run 03 [options]  -> push, run detached on the worker, pull results)

Options
  --matrix PATH        experiment matrix (default <scene>/botany_catalog/experiments_matrix.json)
  --family F[,F]       only these families          --ids A[,B]     only these experiment ids
  --gpus 0,1,2,3,4     GPU pool (one job per slot)  --slots-per-gpu N   concurrent jobs per GPU (default 1)
  --timeout S          per-stage timeout override   --retries N     retries of a crashed stage (default 1)
  --force              ignore the cache             --force-stage S rerun stage S (generate|warp|render|collate) and after
  --limit N            first N jobs only            --list / --dry-run   show the expanded queue, run nothing
  --local              this machine: /Applications Blender, no CUDA (GPUs become CPU slots)

Each experiment is a pipeline of stages, each a separate process in its own process group (crash isolation; a
timeout kills the whole group): generate (Blender specimen / control / import / external generator) -> warp (Warp
rod calibration on the job's GPU) -> render (Cycles OptiX light stage) -> collate (contact sheet, metrics.json).
Every stage writes a stamp <exp>/.stages/<stage>.json holding a hash of the job spec, the stage's source files and
the upstream stamps; a stage is skipped when its stamp matches and its outputs exist, so a killed run resumes where
it stopped and an edited script or parameter re-runs exactly what it affects. A per-experiment lock prevents two
runners writing the same folder. metrics.json is written atomically (tmp + rename) at the end of each job.
A sampler thread polls nvidia-smi (per GPU memory/utilisation and per-process memory) and attributes peak VRAM to
the job whose process group owns the process. Run manifests: <scene>/experiments/_runs/<run_id>.json (+ latest.json).

Outputs per experiment, <scene>/experiments/<exp_id>/:
  overcast.png porch.png headlight.png headlight_dry.png backlight.png macro.png skyline.png silhouette.png
  classes.png dark.png shadow_gt.png shadow_ref.png deep_shadow.npz scene_stats.json sheet.jpg metrics.json
  runtime/ (botany_meta.json, botany_mesh.bin, botany_modes.json [, botany_gsp2.bin]) for the WebGPU engine
  logs/<stage>.log
"""
import argparse, copy, datetime, hashlib, itertools, json, os, queue, re, shlex, signal, socket, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["generate", "warp", "render", "collate"]
STAGE_SOURCES = {
    "generate": ["harness/stages/botany_specimen.py"],
    "warp": ["harness/stages/botany_warp_modal.py"],
    "render": ["harness/stages/botany_lightstage.py"],
    "collate": ["harness/stages/botany_experiment_runner.py"],
}
STAGE_OUTPUTS = {
    "generate": ["work/asset.blend", "work/specimen.json", "runtime/botany_meta.json"],
    "warp": ["runtime/botany_modes.json", "work/warp_traces.npz"],
    "render": ["overcast.png", "porch.png", "headlight.png", "headlight_dry.png", "backlight.png", "macro.png", "skyline.png",
               "silhouette.png", "classes.png", "dark.png", "shadow_gt.png", "shadow_ref.png", "deep_shadow.npz", "scene_stats.json"],
    "collate": ["sheet.jpg", "metrics.json"],
}
DEFAULT_TIMEOUT = {"generate": 900, "warp": 900, "render": 2400, "collate": 300}
SHEET_ORDER = ["overcast", "porch", "headlight", "backlight", "macro", "skyline", "headlight_dry", "silhouette", "classes"]
STOP = threading.Event()


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def sha(b): return hashlib.sha256(b).hexdigest()
def canon(o): return json.dumps(o, sort_keys=True, separators=(",", ":"))


def atomic_write(path, text):
    path = Path(path); tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text); os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------
# Matrix: explicit experiments + parameter sweeps (cartesian grids), ids made from the varied parameters
# ---------------------------------------------------------------------------------------------------------------
def slug(v):
    return re.sub(r"[^a-zA-Z0-9.]+", "", str(v).replace(".", "p")) if not isinstance(v, (list, tuple)) else "x".join(slug(x) for x in v)


# The design matrix (schema infinite-scenes/botany-experiments/1, written by build.py) names tools; only some are wired
# to a generator here. Each design experiment is translated to an executable spec, or recorded as blocked/held with
# the reason, and design experiments whose executable translation is identical to an earlier one become aliases
# (run once, reported as "not distinct": their design parameters are not implemented yet).
SUBJECT_SPECIES = {"S1_buckler_fern": "broad_buckler", "S2_sitka_sapling": "sitka_sapling", "S4_moss_rock_duff": "moss_cushion",
                   "S5_bracken_tussock_mix": "bracken"}
SUBJECT_GLB = {"S1_buckler_fern": "broad_buckler_fern", "S2_sitka_sapling": "sitka_spruce_sapling", "S4_moss_rock_duff": "feather_moss_cushion",
               "S5_bracken_tussock_mix": "autumn_bracken"}
WIRED = {"blender_gn", "bsdf", "deep_shadow", "warp_sim", "gspl_place", "gspl_fit", "bind_bones", "fal_trellis", "fal_hunyuan3d"}
REP = {"pure_highpoly_mesh": "mesh", "hybrid_mesh_gspl": "hybrid", "relightable_gspl": "gspl", "scanned_mesh_marso_pbr": "mesh"}


def translate_design(e, defaults):
    tools = list(e.get("build", {}).get("tools", [])); subj = e.get("subject"); bp = e.get("build", {}).get("params", {})
    base = {"id": e["id"], "family": e["family"], "subject": subj, "design_name": e.get("name"), "hypothesis": e.get("hypothesis"),
            "representation_design": e.get("representation"), "design_tools": tools, "design_params": bp,
            "stage": dict(defaults.get("stage", {})), "notes": e.get("name", "")}
    rep = REP.get(e.get("representation"), "mesh")
    if "fal_trellis" in tools or "fal_hunyuan3d" in tools:
        prov = "fal_hunyuan" if bp.get("model") == "hunyuan3d" else ("fal_trellis" if bp.get("model") == "trellis" else None)
        glb = ROOT / "scenes/03-forest-house/assets/api_3d" / (prov or "?") / f"{SUBJECT_GLB.get(subj, '?')}.glb"
        if prov and glb.exists() and not bp.get("inputs") and not bp.get("output") == "gaussians":
            return {**base, "generator": "glb", "params": {"path": str(glb.relative_to(ROOT)), "class": "leaf", "representation": rep,
                    "seed": 7}, "provenance": f"existing {prov} GLB (generated earlier; no new API call)"}
        return {**base, "blocked": "needs a new image-to-3D call or ICP fusion (spend not approved)" if e.get("needs_spend_approval")
                else f"no GLB for {subj} from {prov}"}
    if e.get("needs_spend_approval"):
        return {**base, "blocked": "held: external API spend not approved (" + ", ".join(t for t in tools if t not in WIRED) + ")"}
    missing = [t for t in tools if t not in WIRED]
    if missing and "blender_gn" not in tools:
        return {**base, "blocked": "tool not wired in the runner: " + ", ".join(missing)}
    if any(t in ("mtree", "infinigen", "polyhaven_fetch", "valley_fetch", "sggx_fit") for t in tools):
        return {**base, "blocked": "tool not wired in the runner: " + ", ".join(t for t in tools if t not in WIRED)}
    sp = SUBJECT_SPECIES.get(subj)
    if subj == "S5_bracken_tussock_mix" and ("blade_cross_sections" in bp or "molinia" in canon(bp)): sp = "molinia_tuft"
    if not sp:
        return {**base, "blocked": f"no procedural generator for subject {subj} (whole bank / overhang bough not built)"}
    p = {"species": sp, "representation": rep, "seed": 7}
    if "fronds_live" in bp: p["fronds"] = int(bp["fronds_live"][1])
    if "hydration" in bp or "darkening" in bp: p["wet"] = 1.0
    return {**base, "generator": "procedural", "params": p}


def expand(matrix):
    defaults = matrix.get("defaults", {"stage": {"res": 768, "samples": 128}})
    jobs = []
    if str(matrix.get("schema", "")).startswith("infinite-scenes/botany-experiments"):
        sig = {}
        for e in matrix.get("experiments", []):
            j = translate_design(e, defaults)
            if not j.get("blocked"):
                k = canon({kk: j.get(kk) for kk in ("generator", "params", "stage")})
                if k in sig: j["alias_of"] = sig[k]
                else: sig[k] = j["id"]
            jobs.append(j)
        return interleave(jobs)
    for e in matrix.get("experiments", []):
        j = copy.deepcopy(e); j.setdefault("stage", {}); j["stage"] = {**defaults.get("stage", {}), **j["stage"]}
        jobs.append(j)
    for sw in matrix.get("sweeps", []):
        keys = list(sw["grid"]); vals = [sw["grid"][k] for k in keys]
        for combo in itertools.product(*vals):
            p = {**sw.get("base", {}), **dict(zip(keys, combo))}
            short = "_".join(f"{sw.get('abbrev', {}).get(k, k[:3])}{slug(v)}" for k, v in zip(keys, combo))
            jobs.append({"id": f"{sw['prefix']}_{short}", "family": sw["family"], "generator": sw.get("generator", "procedural"),
                         "params": p, "stage": {**defaults.get("stage", {}), **sw.get("stage", {})}, "sweep": sw["prefix"], "subject": sw.get("subject"),
                         "timeout_s": sw.get("timeout_s"), "notes": sw.get("notes", "")})
    seen = set()
    for j in jobs:
        if j["id"] in seen: raise SystemExit(f"duplicate experiment id {j['id']}")
        seen.add(j["id"])
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", j["id"]): raise SystemExit(f"bad experiment id {j['id']!r}")
    return interleave(jobs)


def interleave(jobs):
    """Round-robin over families so a partial overnight run still covers every family."""
    by = {}
    for j in jobs: by.setdefault(j["family"], []).append(j)
    out = []
    for group in itertools.zip_longest(*by.values()):
        out += [j for j in group if j]
    return out


# ---------------------------------------------------------------------------------------------------------------
# GPU telemetry
# ---------------------------------------------------------------------------------------------------------------
class Telemetry(threading.Thread):
    def __init__(self, period=0.5):
        super().__init__(daemon=True); self.period = period; self.lock = threading.Lock()
        self.gpu = {}        # index -> {"mem": MiB, "util": %, "power": W}
        self.watch = {}      # token -> {"gpu": i, "pgid": g, "peak_gpu_mem": MiB, "peak_proc_mem": MiB, "util_sum": x, "n": k}
        self.ok = subprocess.run(["which", "nvidia-smi"], capture_output=True).returncode == 0
        self.uuid = {}

    def run(self):
        if not self.ok: return
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            self.uuid = {l.split(",")[1].strip(): int(l.split(",")[0]) for l in r.stdout.strip().splitlines()}
        except Exception: pass
        while not STOP.is_set():
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10)
                g = {}
                for l in r.stdout.strip().splitlines():
                    i, m, u, pw = [x.strip() for x in l.split(",")]
                    g[int(i)] = {"mem": float(m), "util": float(u), "power": float(pw) if pw not in ("[N/A]", "") else None}
                r2 = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=10)
                procs = []
                for l in r2.stdout.strip().splitlines():
                    try:
                        u_, pid, mem = [x.strip() for x in l.split(",")]
                        procs.append((self.uuid.get(u_), int(pid), float(mem)))
                    except ValueError: pass
                with self.lock:
                    self.gpu = g
                    for w in self.watch.values():
                        gi = g.get(w["gpu"])
                        if gi:
                            w["peak_gpu_mem"] = max(w["peak_gpu_mem"], gi["mem"]); w["util_sum"] += gi["util"]; w["n"] += 1
                        pm = 0.0
                        for (gidx, pid, mem) in procs:
                            try:
                                if os.getpgid(pid) == w["pgid"]: pm += mem
                            except (ProcessLookupError, PermissionError): pass
                        w["peak_proc_mem"] = max(w["peak_proc_mem"], pm)
            except Exception:
                pass
            STOP.wait(self.period)

    def start_watch(self, token, gpu, pgid):
        with self.lock:
            self.watch[token] = {"gpu": gpu, "pgid": pgid, "peak_gpu_mem": 0.0, "peak_proc_mem": 0.0, "util_sum": 0.0, "n": 0,
                                 "baseline_mem": self.gpu.get(gpu, {}).get("mem")}

    def end_watch(self, token):
        with self.lock:
            w = self.watch.pop(token, None)
        if not w: return {}
        return {"peak_vram_mib": w["peak_proc_mem"] or None, "peak_gpu_mem_mib": w["peak_gpu_mem"] or None,
                "gpu_baseline_mib": w["baseline_mem"], "mean_util_pct": round(w["util_sum"] / w["n"], 1) if w["n"] else None}


# ---------------------------------------------------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------------------------------------------------
class Job:
    def __init__(self, spec, args, scene_rel):
        self.spec = spec; self.args = args; self.scene_rel = scene_rel
        self.dir = ROOT / scene_rel / "experiments" / spec["id"]
        self.result = {"id": spec["id"], "family": spec["family"], "status": "queued", "stages": {}}

    def stage_key(self, stage, upstream):
        h = hashlib.sha256()
        spec = {k: v for k, v in self.spec.items() if k not in ("notes",)}
        h.update(canon(spec).encode())
        for f in STAGE_SOURCES[stage]: h.update((ROOT / f).read_bytes())
        for u in upstream: h.update(u.encode())
        if stage == "generate" and self.spec.get("generator") == "glb" and self.spec.get("params", {}).get("path"):
            p = Path(self.spec["params"]["path"]); h.update(p.read_bytes() if p.exists() else b"missing")
        return h.hexdigest()[:20]

    def cached(self, stage, key):
        st = self.dir / ".stages" / f"{stage}.json"
        if not st.exists(): return False
        try: d = json.loads(st.read_text())
        except Exception: return False
        return d.get("key") == key and d.get("status") == "ok" and all((self.dir / o).exists() for o in STAGE_OUTPUTS[stage])

    def lock(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        lk = self.dir / ".lock"
        try:
            fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{socket.gethostname()}:{os.getpid()}".encode()); os.close(fd); return True
        except FileExistsError:
            host, _, pid = lk.read_text().partition(":")
            if host == socket.gethostname():
                try: os.kill(int(pid), 0)
                except (ProcessLookupError, ValueError):
                    lk.unlink(missing_ok=True); return self.lock()       # stale lock from a dead runner
            return False

    def unlock(self): (self.dir / ".lock").unlink(missing_ok=True)

    def command(self, stage, gpu, jobfile):
        a = self.args; d = shlex.quote(str(self.dir)); jf = shlex.quote(str(jobfile))
        sys.path.insert(0, str(ROOT / "harness"))
        from lib.env import find_blender
        blender = find_blender(prefer_repo_wrapper=not a.local)
        py = sys.executable
        if stage == "generate":
            pre = ""
            if self.spec.get("generator") == "external_cmd":
                cmd = self.spec["params"]["command"].format(exp_dir=self.dir, work=self.dir / "work", root=ROOT)
                pre = f"{cmd} && test -s {shlex.quote(str(self.dir / 'work/asset.glb'))} && "
            return pre + f"{shlex.quote(blender)} -b --factory-startup --python-exit-code 1 -P harness/stages/botany_specimen.py -- {d} {jf}"
        if stage == "warp":
            dev = "cpu" if (a.local or gpu is None) else "cuda:0"
            return f"{shlex.quote(py)} -I harness/stages/botany_warp_modal.py {d} --device {dev}"
        if stage == "render":
            return f"{shlex.quote(blender)} -b --factory-startup --python-exit-code 1 -P harness/stages/botany_lightstage.py -- {d} {jf}"
        raise ValueError(stage)

    def run_stage(self, stage, gpu, tel, jobfile):
        logs = self.dir / "logs"; logs.mkdir(exist_ok=True)
        timeout = self.args.timeout or self.spec.get("timeout_s") or DEFAULT_TIMEOUT[stage]
        env = {**os.environ, "PYTHONHASHSEED": "0", "HF_HOME": str(ROOT / "hf_cache")}
        if gpu is not None: env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if stage == "collate":
            t = time.time(); collate(self); return {"status": "ok", "seconds": round(time.time() - t, 2)}
        cmd = self.command(stage, gpu, jobfile)
        tries = 1 + self.args.retries
        rec = {}
        for attempt in range(tries):
            if STOP.is_set(): return {"status": "stopped"}
            t = time.time()
            with open(logs / f"{stage}.log", "w") as lf:
                lf.write(f"# {now()} gpu={gpu} attempt={attempt + 1}\n# {cmd}\n"); lf.flush()
                p = subprocess.Popen(cmd, shell=True, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                token = f"{self.spec['id']}:{stage}:{attempt}"
                tel.start_watch(token, gpu, p.pid)
                status = "ok"
                try:
                    while True:
                        try: rc = p.wait(timeout=1.0); break
                        except subprocess.TimeoutExpired:
                            if STOP.is_set(): kill_group(p); status = "stopped"; rc = -1; break
                            if time.time() - t > timeout: kill_group(p); status = "timeout"; rc = -9; break
                finally:
                    telem = tel.end_watch(token)
                if status == "ok" and rc != 0: status = "crashed"
            missing = [o for o in STAGE_OUTPUTS[stage] if not (self.dir / o).exists()]
            if status == "ok" and missing: status = "missing_outputs"
            rec = {"status": status, "returncode": rc, "seconds": round(time.time() - t, 2), "attempt": attempt + 1, "gpu": gpu,
                   "missing": missing, **telem}
            if status in ("ok", "timeout", "stopped") and not (status == "timeout" and self.args.retry_timeouts): break
        if rec["status"] != "ok":
            tail = (logs / f"{stage}.log").read_text(errors="replace")[-1500:]
            rec["log_tail"] = tail
        return rec

    def run(self, gpu, tel):
        if not self.lock():
            self.result["status"] = "locked"; return self.result
        try:
            (self.dir / ".stages").mkdir(parents=True, exist_ok=True)
            jobfile = self.dir / "job.json"
            atomic_write(jobfile, json.dumps({**self.spec, "scene_dir": self.scene_rel}, indent=1))
            upstream = []; t0 = time.time()
            force_from = STAGES.index(self.args.force_stage) if self.args.force_stage else None
            self.result["status"] = "running"; self.result["gpu"] = gpu; self.result["started"] = now()
            for i, stage in enumerate(STAGES):
                key = self.stage_key(stage, upstream)
                forced = self.args.force or (force_from is not None and i >= force_from)
                if not forced and self.cached(stage, key):
                    self.result["stages"][stage] = {"status": "cached", "key": key}
                    upstream.append(key); continue
                rec = self.run_stage(stage, gpu, tel, jobfile)
                rec["key"] = key; rec["finished"] = now()
                self.result["stages"][stage] = rec
                atomic_write(self.dir / ".stages" / f"{stage}.json", json.dumps(rec, indent=1))
                if rec["status"] != "ok":
                    self.result["status"] = rec["status"]; self.result["failed_stage"] = stage
                    write_metrics(self, failed=True); return self.result
                upstream.append(key)
            self.result["status"] = "ok"; self.result["seconds"] = round(time.time() - t0, 2)
            write_metrics(self, failed=False)
            return self.result
        except Exception as e:                                       # runner-side bug: isolate it to this job
            self.result["status"] = "runner_error"; self.result["error"] = repr(e)
            try: write_metrics(self, failed=True)
            except Exception: pass
            return self.result
        finally:
            self.unlock()


def kill_group(p):
    try:
        os.killpg(p.pid, signal.SIGTERM); time.sleep(3)
        if p.poll() is None: os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError: pass
    try: p.wait(timeout=10)
    except Exception: pass


# ---------------------------------------------------------------------------------------------------------------
# Collate: contact sheet + metrics.json
# ---------------------------------------------------------------------------------------------------------------
def collate(job):
    from PIL import Image, ImageDraw
    d = job.dir; tile = 384
    ims = []
    for n in SHEET_ORDER:
        p = d / f"{n}.png"
        im = Image.open(p).convert("RGB") if p.exists() else Image.new("RGB", (tile, tile), (60, 0, 0))
        im = im.resize((tile, tile), Image.LANCZOS)
        ImageDraw.Draw(im).text((6, 4), n, fill=(255, 230, 120))
        ims.append(im)
    cols = 3; rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile + 28), (12, 12, 12))
    for i, im in enumerate(ims): sheet.paste(im, ((i % cols) * tile, 28 + (i // cols) * tile))
    sp = json.loads((d / "work/specimen.json").read_text()) if (d / "work/specimen.json").exists() else {}
    ImageDraw.Draw(sheet).text((8, 8), f"{job.spec['id']}  family={job.spec['family']}  gen={job.spec.get('generator')}  "
                               f"tris={sp.get('triangles')}  splats={sp.get('splats')}", fill=(230, 230, 230))
    sheet.save(d / "sheet.jpg", quality=90)
    write_metrics(job, failed=False, final=False)


def write_metrics(job, failed, final=True):
    d = job.dir
    def load(p):
        try: return json.loads((d / p).read_text())
        except Exception: return None
    sp = load("work/specimen.json") or {}
    stats = load("scene_stats.json") or {}
    modes = load("runtime/botany_modes.json") or {}
    files = {}
    for p in sorted(d.glob("*.png")) + sorted(d.glob("*.npz")) + sorted(d.glob("runtime/*")):
        files[str(p.relative_to(d))] = {"bytes": p.stat().st_size}
    m = {
        "id": job.spec["id"], "family": job.spec["family"], "generator": job.spec.get("generator"), "params": job.spec.get("params", {}),
        "sweep": job.spec.get("sweep"), "status": "failed" if failed else ("ok" if final else "collating"),
        "result": job.result, "host": socket.gethostname(), "written": now(),
        "specimen": {k: sp.get(k) for k in ("species", "triangles", "runtime_triangles", "splats", "organs", "build_s", "blender")},
        "n_rods": len(sp.get("rods", [])),
        "stage": {k: stats.get(k) for k in ("device", "samples", "res", "triangles", "bounds", "size_m", "timings_s", "stage_s", "rigs", "materials")},
        "warp": {"solver": modes.get("solver"), "simulated": modes.get("simulated"),
                 "archetypes": {k: {kk: v.get(kk) for kk in ("f1_hz", "f2_hz", "zeta1", "zeta2", "raindrop_2p5mm_kick_mm", "raindrop_recoil_tau_s", "gust_6p5ms_tip_m")}
                                for k, v in (modes.get("archetypes") or {}).items() if k in (modes.get("simulated") or [])}},
        "files": files,
    }
    atomic_write(d / "metrics.json", json.dumps(m, indent=1))


# ---------------------------------------------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--matrix"); ap.add_argument("--family"); ap.add_argument("--ids")
    ap.add_argument("--extra", help="extra executable sweeps (default <scene>/botany_catalog/runner_sweeps.json; 'none' to skip)")
    ap.add_argument("--gpus", default="0,1,2,3,4"); ap.add_argument("--slots-per-gpu", type=int, default=1)
    ap.add_argument("--timeout", type=float); ap.add_argument("--retries", type=int, default=1); ap.add_argument("--retry-timeouts", action="store_true")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--force-stage", choices=STAGES)
    ap.add_argument("--limit", type=int); ap.add_argument("--list", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--stage-override", help='JSON merged into every job\'s light-stage settings, e.g. \'{"res":384,"samples":32}\' for a smoke test')
    a = ap.parse_args()
    scene = Path(a.scene)
    scene_rel = str((ROOT / scene).resolve().relative_to(ROOT)) if (ROOT / scene).exists() else str(scene)
    mpath = Path(a.matrix) if a.matrix else ROOT / scene_rel / "botany_catalog/experiments_matrix.json"
    jobs = expand(json.loads(mpath.read_text()))
    xpath = None if a.extra == "none" else (Path(a.extra) if a.extra else ROOT / scene_rel / "botany_catalog/runner_sweeps.json")
    if xpath and xpath.exists() and xpath.resolve() != mpath.resolve():
        jobs = interleave(jobs + expand(json.loads(xpath.read_text())))
    if a.family: fams = set(a.family.split(",")); jobs = [j for j in jobs if j["family"] in fams]
    if a.ids: ids = a.ids.split(","); jobs = [j for j in jobs if j["id"] in ids]
    if a.limit: jobs = jobs[:a.limit]
    if a.stage_override:
        ov = json.loads(a.stage_override)
        for j in jobs: j["stage"] = {**j.get("stage", {}), **ov}
    if a.list or a.dry_run:
        for j in jobs:
            what = ("BLOCKED " + j["blocked"]) if j.get("blocked") else (f"alias of {j['alias_of']}" if j.get("alias_of") else canon(j.get("params", {})))
            print(f"{j['id']:44s} {j['family']:14s} {str(j.get('generator', '-')):11s} {what[:110]}")
        n_run = sum(1 for j in jobs if not j.get("blocked") and not j.get("alias_of"))
        print(f"{len(jobs)} experiments, {n_run} distinct runnable, {sum(1 for j in jobs if j.get('alias_of'))} aliases, "
              f"{sum(1 for j in jobs if j.get('blocked'))} blocked"); return
    gpus = [None] if a.local else [int(g) for g in a.gpus.split(",") if g != ""]
    slots = [g for g in gpus for _ in range(a.slots_per_gpu)]
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rdir = ROOT / scene_rel / "experiments/_runs"; rdir.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": run_id, "host": socket.gethostname(), "started": now(), "matrix": str(mpath.relative_to(ROOT)) if mpath.is_relative_to(ROOT) else str(mpath),
                "matrix_sha": sha(mpath.read_bytes()), "argv": sys.argv, "gpus": gpus, "slots": len(slots), "n_jobs": len(jobs),
                "jobs": {j["id"]: {"status": "queued", "family": j["family"]} for j in jobs}}
    mlock = threading.Lock()
    def save_manifest():
        with mlock:
            c = {}
            for v in manifest["jobs"].values(): c[v["status"]] = c.get(v["status"], 0) + 1
            manifest["counts"] = c; manifest["updated"] = now()
            txt = json.dumps(manifest, indent=1)
            atomic_write(rdir / f"{run_id}.json", txt); atomic_write(rdir / "latest.json", txt)
    save_manifest()
    tel = Telemetry(); tel.start()
    q = queue.Queue()
    for j in jobs:
        if j.get("blocked") or j.get("alias_of"):
            d = ROOT / scene_rel / "experiments" / j["id"]; d.mkdir(parents=True, exist_ok=True)
            st = "blocked" if j.get("blocked") else "alias"
            atomic_write(d / "metrics.json", json.dumps({"id": j["id"], "family": j["family"], "status": st, "spec": j,
                                                         "reason": j.get("blocked") or f"same executable spec as {j['alias_of']}",
                                                         "alias_of": j.get("alias_of"), "written": now()}, indent=1))
            manifest["jobs"][j["id"]].update(status=st)
        else:
            q.put(j)
    save_manifest()

    def on_signal(sig, frm):
        print(f"[{now()}] signal {sig}: stopping (running stages are killed, finished stages stay cached)", flush=True); STOP.set()
    signal.signal(signal.SIGINT, on_signal); signal.signal(signal.SIGTERM, on_signal)

    def worker(gpu):
        while not STOP.is_set():
            try: spec = q.get_nowait()
            except queue.Empty: return
            job = Job(spec, a, scene_rel)
            with mlock: manifest["jobs"][spec["id"]].update(status="running", gpu=gpu, started=now())
            save_manifest()
            res = job.run(gpu, tel)
            summ = {"status": res["status"], "gpu": gpu, "seconds": res.get("seconds"), "failed_stage": res.get("failed_stage"),
                    "stages": {k: {kk: v.get(kk) for kk in ("status", "seconds", "peak_vram_mib", "mean_util_pct")} for k, v in res["stages"].items()}}
            with mlock: manifest["jobs"][spec["id"]].update(summ, finished=now())
            save_manifest()
            print(f"[{now()}] gpu {gpu} {spec['id']}: {res['status']}" + (f" at {res.get('failed_stage')}" if res.get("failed_stage") else "")
                  + (f" ({res.get('seconds')} s)" if res.get("seconds") else ""), flush=True)
    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in slots]
    for t in threads: t.start()
    try:
        while any(t.is_alive() for t in threads): time.sleep(0.5)
    finally:
        STOP.set()
        manifest["finished"] = now(); save_manifest()
    c = manifest.get("counts", {})
    print(f"[{now()}] run {run_id} done: {c}", flush=True)
    print("RESULT", json.dumps({"run_id": run_id, "counts": c}))


if __name__ == "__main__":
    main()
