"""Declarative, idempotent build DAG for a scene bundle.

Reads scenes/<name>/scene.json, tracks stage script + manifest fingerprints on the worker in
scenes/<name>/bundle/.build_state.json, runs only dirty or requested stages in topological order,
prevents stale before_reach/with_cables caches and bundle.json section drops (such as wind or gbuffer),
validates the finished bundle before pulling it locally, and optionally runs verification judges.
"""
import hashlib, json, shlex, sys, time
from pathlib import Path

# Canonical topological order.
# Heavy upstream stages (read_depth, model_street, proxy, event_render) only run when explicitly requested
# via --from <stage> / --only <stage> / --all, or when their outputs are missing on the worker.
STAGES = [
    # Upstream geometry / Cycles renders
    "read_depth",
    "model_street",
    "split_lights",
    "proxy",
    "event_render",
    # Fast bundle assembly chain
    "extend_lights",
    "cables",
    "objects",
    "event_layers",
    "air",
    "wind",
    "gbuffer",
]

UPSTREAM = {"read_depth", "model_street", "proxy", "event_render"}

# Direct DAG dependencies (used to cascade dirty stages downstream).
DEPS = {
    "read_depth": [],
    "model_street": ["read_depth"],
    "proxy": ["read_depth", "model_street", "split_lights"],
    "event_render": ["proxy"],
    "split_lights": ["read_depth"],
    "extend_lights": ["split_lights", "proxy"],
    "cables": ["extend_lights"],
    "objects": ["split_lights", "read_depth"],
    "event_layers": ["cables", "event_render"],
    "air": ["event_layers"],
    "wind": ["read_depth"],
    "gbuffer": ["cables", "objects"],
}

STAGE_SCRIPTS = {
    "read_depth": "harness/stages/read_depth.py",
    "model_street": "harness/stages/model_street.py",
    "proxy": "harness/stages/proxy_depth.py",
    "event_render": "harness/stages/event_headlights.py",
    "split_lights": "harness/stages/split_lights.py",
    "extend_lights": "harness/stages/extend_lights.py",
    "cables": "harness/stages/cables.py",
    "objects": "harness/stages/objects.py",
    "event_layers": "harness/stages/event_layers.py",
    "air": "harness/stages/air.py",
    "wind": "harness/stages/wind.py",
    "gbuffer": "harness/stages/gbuffer.py",
}

BUNDLE_STAGES = [s for s in STAGES if s not in UPSTREAM]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    if path.exists():
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _stage_fingerprint(root: Path, cfg: dict, stage: str) -> str:
    """Stable hash of the stage script plus its relevant manifest config."""
    script_hash = _sha256_file(root / STAGE_SCRIPTS[stage])
    cfg_slice = {
        "read_depth": {},
        "model_street": {},
        "proxy": cfg.get("proxy", {}),
        "event_render": cfg.get("events", []),
        "split_lights": cfg.get("split_lights", {}),
        "extend_lights": cfg.get("extend_lights", {}),
        "cables": cfg.get("cables", {}),
        "objects": cfg.get("objects", []),
        "event_layers": cfg.get("events", []),
        "air": cfg.get("air", {}),
        "wind": cfg.get("wind", {}),
        "gbuffer": cfg.get("gbuffer", {}),
    }.get(stage, {})
    payload = json.dumps({"script": script_hash, "cfg": cfg_slice}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _downstream(seeds: set[str], pool: set[str]) -> set[str]:
    """Return seeds plus all transitive downstream dependents within pool."""
    dirty = set(seeds) & pool
    changed = True
    while changed:
        changed = False
        for s in pool:
            if s not in dirty and any(d in dirty for d in DEPS[s]):
                dirty.add(s)
                changed = True
    return dirty


def _events_of_kind(cfg: dict, kind: str) -> list[dict]:
    out = []
    for e in cfg.get("events", []):
        ek = e.get("kind", "light_atlas")
        if ek == kind:
            out.append(e)
    return out


def _worker_probe(ssh, sd_name: str, cfg: dict) -> dict:
    """Read worker-side .build_state.json and key file existence in one SSH call."""
    ext_tag = cfg.get("extend_lights", {}).get("proxy_tag", cfg.get("proxy", {}).get("tag", "m1"))
    ev_checks = [f"proxy/{e['proxy_tag']}/{e.get('name', e['id'])}_0.npy" for e in _events_of_kind(cfg, "light_atlas")]
    code = f"""
import json
from pathlib import Path
sd = Path("scenes/{sd_name}")
st_p = sd / "bundle/.build_state.json"
state = json.loads(st_p.read_text()) if st_p.exists() else {{}}
bj_p = sd / "bundle/bundle.json"
bj = json.loads(bj_p.read_text()) if bj_p.exists() else {{}}
checks = {{
    "moge": (sd / "read/moge_raw.npz").exists(),
    "model": (sd / "proxy/model/model.json").exists(),
    "proxy": (sd / "proxy/{ext_tag}/pass_sky.npy").exists(),
    "cables_found": (sd / "plate/cables_found.json").exists(),
    "wind_png": (sd / "bundle/wind.png").exists(),
    "gbuffer_png": (sd / "bundle/gbuffer.png").exists(),
    "before_reach": (sd / "bundle/before_reach/base.jpg").exists(),
    "events_rendered": all((sd / p).exists() for p in {ev_checks!r}),
    "has_wind_meta": "wind" in bj,
    "has_gbuf_meta": "gbuffer" in bj,
    "has_air_meta": "air" in bj,
    "has_reach_meta": "reach" in bj,
}}
print(json.dumps({{"state": state, "checks": checks}}))
"""
    r = ssh(f".venv/bin/python -c {shlex.quote(code)}", capture_output=True, text=True)
    line = next((l for l in reversed(r.stdout.splitlines()) if l.startswith("{")), "{}")
    return json.loads(line)


def _sync_event_metadata(ssh, sd_name: str, cfg: dict):
    """Merge declarative event & stream descriptors from scene.json into bundle.json."""
    evs = cfg.get("events", [])
    stream_meta = cfg.get("stream")
    if not evs and not stream_meta:
        return
    keep_fields = (
        "id", "kind", "label", "hotkey", "url_param", "lead_s", "duration_s",
        "schedule", "channel", "effect", "dark_s", "audio", "audio_file",
        "tags", "leaves_patch", "persistent", "loop", "machine", "flying", "foliage", "paired_with",
    )
    meta = {}
    for e in evs:
        eid = e.get("id", e.get("name"))
        m = {k: e[k] for k in keep_fields if k in e}
        m["id"] = eid
        m.setdefault("kind", "light_atlas")
        meta[eid] = m
    code = f"""
import json
from pathlib import Path
p = Path("scenes/{sd_name}/bundle/bundle.json")
b = json.loads(p.read_text())
if {stream_meta!r}:
    b["stream"] = {stream_meta!r}
evb = b.setdefault("events", {{}})
for eid, m in {meta!r}.items():
    evb.setdefault(eid, {{}}).update(m)
p.write_text(json.dumps(b, indent=1))
"""
    ssh(f".venv/bin/python -c {shlex.quote(code)}")


def _validate_bundle(ssh, sd_name: str, cfg: dict, has_cables: bool):
    """Fail loudly if any required bundle.json section or referenced asset is missing/empty."""
    need_keys = ["light_gamma", "depth_near_m", "air", "wind", "gbuffer"]
    if cfg.get("extend_lights", {}).get("enabled", True):
        need_keys.append("reach")
    if has_cables and cfg.get("cables", {}).get("enabled", True):
        need_keys.append("cables")
    if cfg.get("objects"):
        need_keys.append("objects")
    if cfg.get("events"):
        need_keys.append("events")
    expected_evs = [(e.get("id", e.get("name")), e.get("kind", "light_atlas")) for e in cfg.get("events", [])]
    code = f"""
import json, sys
from pathlib import Path
sd = Path("scenes/{sd_name}")
b = sd / "bundle"
bj = json.loads((b / "bundle.json").read_text())
missing_keys = [k for k in {need_keys!r} if k not in bj]
files = ["base.jpg", "light_wall.jpg", "light_far.jpg", "off_fix.jpg", "depth.png", "plate.jpg"]
if bj.get("has_alley"): files.append("light_alley.jpg")
if "cables" in bj and "strips" in bj["cables"]: files.append(bj["cables"]["strips"]["file"])
bad_events = []
if "events" in bj:
    for eid, ekind in {expected_evs!r}:
        ev = bj["events"].get(eid)
        if not ev:
            bad_events.append(f"missing:{{eid}}")
            continue
        if ev.get("audio_file"):
            files.append(ev["audio_file"])
        if ekind == "light_atlas":
            if "file" not in ev or "keys" not in ev: bad_events.append(f"incomplete:{{eid}}")
            else: files.append(ev["file"])
        elif ekind == "actor":
            if "file" not in ev or "frames" not in ev: bad_events.append(f"incomplete:{{eid}}")
            else:
                files.append(ev["file"])
                for tk in ("albedo", "normal", "orm"):
                    tf = (ev.get("textures") or {{}}).get(tk)
                    if tf: files.append(tf)
        elif ekind == "state_patch":
            if "file" not in ev: bad_events.append(f"incomplete:{{eid}}")
            else: files.append(ev["file"])
        elif ekind == "channel":
            if "channel" not in ev or "effect" not in ev: bad_events.append(f"incomplete:{{eid}}")
if "wind" in bj and "file" in bj["wind"]: files.append(bj["wind"]["file"])
if "gbuffer" in bj and "file" in bj["gbuffer"]: files.append(bj["gbuffer"]["file"])
bad_files = [f for f in files if not (b / f).exists() or (b / f).stat().st_size == 0]
if missing_keys or bad_files or bad_events:
    print(json.dumps({{"ok": False, "missing_keys": missing_keys, "bad_files": bad_files, "bad_events": bad_events}}))
    sys.exit(1)
print(json.dumps({{"ok": True, "keys": sorted(bj.keys()), "events": sorted(bj.get("events", {{}}).keys()), "files_checked": len(files)}}))
"""
    r = ssh(f".venv/bin/python -c {shlex.quote(code)}", capture_output=True, text=True, check=False)
    print("validate :", (r.stdout or r.stderr).strip())
    if r.returncode != 0:
        sys.exit(f"bundle validation failed for {sd_name}")


def _write_build_state(ssh, sd_name: str, state: dict):
    payload = json.dumps(state, indent=1, sort_keys=True)
    code = f"""
from pathlib import Path
p = Path("scenes/{sd_name}/bundle/.build_state.json")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text({payload!r})
"""
    ssh(f".venv/bin/python -c {shlex.quote(code)}")


def run_build(root: Path, sd: Path, argv: list[str], *, push, ssh, py, blender, pull, gpu: int = 0):
    """Execute the scene build DAG."""
    manifest_p = sd / "scene.json"
    if not manifest_p.exists():
        sys.exit(f"missing {manifest_p} — create scene.json first")
    cfg = json.loads(manifest_p.read_text())

    # Parse build flags
    from_stage = None
    only_stage = None
    dry_run = "--dry-run" in argv
    force = "--force" in argv
    force_wind = "--with-wind" in argv
    include_all = "--all" in argv
    no_pull = "--no-pull" in argv
    no_verify = "--no-verify" in argv
    if "--from" in argv:
        from_stage = argv[argv.index("--from") + 1]
        if from_stage not in STAGES:
            sys.exit(f"unknown stage {from_stage!r}; choose from {', '.join(STAGES)}")
    if "--only" in argv:
        only_stage = argv[argv.index("--only") + 1]
        if only_stage not in STAGES:
            sys.exit(f"unknown stage {only_stage!r}; choose from {', '.join(STAGES)}")

    # Sync harness + scene.json first so remote worker has latest scripts (no-op when running locally)
    if not dry_run:
        from lib.env import get_worker
        worker, wroot = get_worker()
        push()
        if worker:
            ssh(f"mkdir -p scenes/{sd.name}")
            import subprocess
            subprocess.run(
                ["rsync", "-a", str(manifest_p), f"{worker}:{wroot}/scenes/{sd.name}/scene.json"],
                check=True,
            )

    probe = _worker_probe(ssh, sd.name, cfg)
    prev_state = probe.get("state", {})
    checks = probe.get("checks", {})
    fps = {s: _stage_fingerprint(root, cfg, s) for s in STAGES}

    # Determine eligible stage pool
    if only_stage:
        plan = [only_stage]
    else:
        pool = set(BUNDLE_STAGES)
        if include_all or (from_stage in UPSTREAM):
            pool = set(STAGES)
        # Auto-include missing upstream prerequisites
        if not checks.get("moge"):
            pool.add("read_depth")
        if not checks.get("proxy"):
            pool.update({"model_street", "proxy"})
        if cfg.get("events") and not checks.get("events_rendered"):
            pool.add("event_render")

        seeds = set()
        if force:
            seeds = set(pool)
        elif from_stage:
            seeds.add(from_stage)
            # If starting at split_lights, only rebuild wind when --with-wind or wind file/metadata is missing
            if force_wind or not checks.get("wind_png") or not checks.get("has_wind_meta"):
                seeds.add("wind")
        else:
            # Auto-detect dirty stages from fingerprints or missing outputs/metadata
            for s in pool:
                if prev_state.get(s) != fps[s]:
                    seeds.add(s)
            if not checks.get("wind_png") or not checks.get("has_wind_meta"):
                seeds.add("wind")
            if not checks.get("gbuffer_png") or not checks.get("has_gbuf_meta"):
                seeds.add("gbuffer")
            if not checks.get("has_air_meta"):
                seeds.add("air")
            if cfg.get("extend_lights", {}).get("enabled", True) and not checks.get("has_reach_meta"):
                seeds.add("extend_lights")

        dirty = _downstream(seeds, pool)
        # Keep wind skipped unless explicitly dirty/missing/requested (CFD only depends on moge_raw + wind.dir)
        if "wind" in dirty and not force and not force_wind and from_stage not in ("read_depth", "wind"):
            if checks.get("wind_png") and prev_state.get("wind") == fps["wind"]:
                dirty.discard("wind")

        plan = [s for s in STAGES if s in dirty]

    # Filter out disabled stages
    if not cfg.get("extend_lights", {}).get("enabled", True):
        plan = [s for s in plan if s != "extend_lights"]
    if not (checks.get("cables_found") and cfg.get("cables", {}).get("enabled", True)):
        plan = [s for s in plan if s != "cables"]
    if not cfg.get("objects"):
        plan = [s for s in plan if s != "objects"]
    if not cfg.get("events"):
        plan = [s for s in plan if s not in ("event_render", "event_layers")]
    elif not _events_of_kind(cfg, "light_atlas"):
        plan = [s for s in plan if s != "event_render"]

    print(f"build {sd.name}:")
    for s in STAGES:
        if s in plan:
            tag = "RUN"
        elif prev_state.get(s) == fps[s]:
            tag = "cached"
        elif s in UPSTREAM:
            tag = "upstream-ok"
        else:
            tag = "skip"
        print(f"  {s:14s} [{tag:11s}] fp={fps[s]}")

    if dry_run:
        return
    if not plan:
        print("All stages up to date. Validating bundle...")
        _validate_bundle(ssh, sd.name, cfg, checks.get("cables_found", False))
        return

    # Snapshot bundle.json["wind"] and pre-baked actor events before split_lights so lighting rebuilds never wipe them
    preserved_wind = None
    preserved_actors = {}
    if "split_lights" in plan:
        r = ssh(
            f".venv/bin/python -c {shlex.quote(f'import json; from pathlib import Path; p=Path(\"scenes/{sd.name}/bundle/bundle.json\"); b=json.loads(p.read_text()) if p.exists() else {{}}; print(json.dumps({{\"wind\": b.get(\"wind\"), \"actors\": {{k:v for k,v in b.get(\"events\",{{}}).items() if v.get(\"kind\")==\"actor\"}}}}))')}",
            capture_output=True,
            text=True,
        )
        snap = json.loads(r.stdout.strip() or "{}")
        if "wind" not in plan and checks.get("wind_png"):
            preserved_wind = snap.get("wind")
        preserved_actors = snap.get("actors") or {}

    state = dict(prev_state)
    t_all = time.time()

    for stage in plan:
        t0 = time.time()
        print(f"\n==> [{stage}]")
        if stage == "read_depth":
            py(sd, "stages/read_depth", [], gpu=gpu)
        elif stage == "model_street":
            py(sd, "stages/model_street", [], gpu=gpu)
        elif stage == "proxy":
            p = cfg.get("proxy", {})
            args = [
                str(p.get("samples", 256)),
                f"sigma={p.get('sigma', 0.03)}",
                f"g={p.get('g', 0.75)}",
                f"tag={p.get('tag', 'm1')}",
                f"model={p.get('model', 1)}",
            ]
            blender(sd, "stages/proxy_depth", args, gpu=gpu)
        elif stage == "event_render":
            for ev in _events_of_kind(cfg, "light_atlas"):
                ename = ev.get("name", ev["id"])
                blender(
                    sd,
                    f"stages/event_{ename}",
                    [ev["proxy_tag"], str(ev.get("keys", 12)), str(ev.get("samples", 160))],
                    gpu=gpu,
                )
        elif stage == "split_lights":
            # Always clear stale downstream caches before split_lights!
            ssh(f"rm -rf scenes/{sd.name}/bundle/before_reach scenes/{sd.name}/bundle/with_cables")
            py(sd, "stages/split_lights", [], gpu=gpu)
            if preserved_wind is not None or preserved_actors:
                restore_code = f"""
import json
from pathlib import Path
p = Path("scenes/{sd.name}/bundle/bundle.json")
b = json.loads(p.read_text())
if {preserved_wind!r} is not None:
    b["wind"] = {preserved_wind!r}
if {preserved_actors!r}:
    evb = b.setdefault("events", {{}})
    for k, v in {preserved_actors!r}.items():
        evb.setdefault(k, v)
p.write_text(json.dumps(b, indent=1))
"""
                ssh(f".venv/bin/python -c {shlex.quote(restore_code)}")
                if preserved_wind is not None:
                    state["wind"] = fps["wind"]
        elif stage == "extend_lights":
            # Clear with_cables before extend_lights so extend_lights writes cleanly from before_reach -> bundle/,
            # and cables build (next) snapshots the fresh extended layers into with_cables/ cleanly.
            ssh(f"rm -rf scenes/{sd.name}/bundle/with_cables")
            tag = cfg.get("extend_lights", {}).get("proxy_tag", cfg.get("proxy", {}).get("tag", "m1"))
            py(sd, "stages/extend_lights", [tag], gpu=gpu)
        elif stage == "cables":
            py(sd, "stages/cables", ["build"], gpu=gpu)
        elif stage == "objects":
            for obj in cfg.get("objects", []):
                box_s = ",".join(str(v) for v in obj["box"])
                py(sd, "stages/objects", [obj["kind"], box_s], gpu=gpu)
        elif stage == "event_layers":
            for ev in _events_of_kind(cfg, "light_atlas"):
                ename = ev.get("name", ev["id"])
                py(sd, "stages/event_layers", [ev["proxy_tag"], ename, str(ev.get("gain", 1.0))], gpu=gpu)
            for ev in _events_of_kind(cfg, "actor"):
                st = ev.get("stage", "stages/event_actor")
                if st in ("skip", "prebuilt", None):
                    continue
                ev_args = [str(x) for x in ev.get("stage_args", [ev["id"]])]
                if ev.get("runner") == "py":
                    py(sd, st, ev_args, gpu=gpu)
                else:
                    blender(sd, st, ev_args, gpu=gpu)
            for ev in _events_of_kind(cfg, "state_patch"):
                py(sd, "stages/event_patch", [ev["id"]], gpu=gpu)
            _sync_event_metadata(ssh, sd.name, cfg)
        elif stage == "air":
            ptag = cfg.get("air", {}).get("proxy_tag")
            py(sd, "stages/air", [ptag] if ptag else [], gpu=gpu)
        elif stage == "wind":
            dx, dz = cfg.get("wind", {}).get("dir", [0.94, -0.34])
            py(sd, "stages/wind", [str(dx), str(dz)], gpu=gpu)
        elif stage == "gbuffer":
            gcfg = cfg.get("gbuffer", {})
            width = str(gcfg.get("width", 4128))
            variants = gcfg.get("variants") or [
                {"mode": gcfg.get("mode", "plate"), "out": "bundle/gbuffer.png"}
            ]
            # Ensure bundle/gbuffer.png runs first so bundle.json["gbuffer"] is guaranteed populated.
            variants = sorted(variants, key=lambda v: 0 if v.get("out") == "bundle/gbuffer.png" else 1)
            for v in variants:
                args = ["--mode", v.get("mode", "plate"), "--width", width, "--out", v["out"]]
                if "regen" in v:
                    args += ["--regen", str(v["regen"])]
                if "base_out" in v:
                    args += ["--base-out", v["base_out"]]
                if "vis_out" in v:
                    args += ["--vis-out", v["vis_out"]]
                py(sd, "stages/gbuffer", args, gpu=gpu)
                if "copy_to" in v:
                    ssh(f"cp scenes/{sd.name}/{shlex.quote(v['out'])} scenes/{sd.name}/{shlex.quote(v['copy_to'])}")

        state[stage] = fps[stage]
        _write_build_state(ssh, sd.name, state)
        print(f"    done [{stage}] in {time.time() - t0:.1f}s")

    print(f"\nBuild finished in {time.time() - t_all:.1f}s.")
    _validate_bundle(ssh, sd.name, cfg, checks.get("cables_found", False))

    if not no_verify:
        for entry in cfg.get("verify_judges", []):
            jname, jargs = (entry[0], [str(x) for x in entry[1:]]) if isinstance(entry, list) else (entry, [])
            print(f"==> [judge/{jname}]")
            py(sd, f"judges/{jname}", jargs, gpu=gpu)

    if not no_pull:
        print(f"==> [pull {sd.name}]")
        pull(sd)
