"""Build into a staging directory. Install a complete candidate explicitly."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from inputs import resolve

HERE = Path(__file__).resolve().parent


def install(scene, folder, spec, actor):
    meta = json.loads((folder / "event_meta.json").read_text())
    if (
        actor not in spec["candidates"]
        or actor in [spec["guide"], *spec.get("baselines", [])]
        or meta["id"] != actor
        or meta["file"] != f"actor_{actor}.bin"
    ):
        raise ValueError("Candidate does not match recipe")
    bundle = scene / "bundle"
    manifest = bundle / "bundle.json"
    kin = json.loads((folder / "kinematics.json").read_text())
    textile = json.loads((folder / "textile.json").read_text())
    binary = folder / meta["file"]
    with binary.open("rb") as stream:
        magic, nv, nt, nf, rate, dur, _, _ = struct.unpack(
            "<4sIIIffII", stream.read(32)
        )
    if (magic, nv, nt, nf, rate) != (
        b"ACT2",
        meta["verts"],
        meta["tris"],
        meta["frames"],
        meta["fps"],
    ) or abs(dur - meta["duration_s"]) > 1e-4:
        raise ValueError("Event metadata disagrees with ACT2")
    if binary.stat().st_size != 32 + 12 * (nv + nt) + nf * (88 + nv * 8):
        raise ValueError("Truncated ACT2")
    if (kin["actor_id"], len(kin["frames"]), kin["fps"]) != (
        actor,
        nf,
        rate,
    ) or not textile["vertices"]:
        raise ValueError("Wrong kinematics or textile diagnostics")
    if any(not (bundle / name).is_file() for name in meta["textures"].values()):
        raise ValueError("Missing registered material texture")

    # Lock the directory inode since the manifest is atomically replaced.
    lock = os.open(bundle, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(manifest.read_text())
        old = data["events"].get(actor)
        if old and (old.get("motion_workflow") != 1 or old["file"] != meta["file"]):
            raise ValueError("Refusing to replace a pre-existing scene actor")
        target = scene / "actors" / actor
        target.mkdir(exist_ok=True, parents=True)
        # Finish every fallible read and copy before publishing the scene asset.
        # The viewer reads the self-contained binary. Publish the manifest last.
        with tempfile.TemporaryDirectory(dir=bundle) as staging:
            staged = Path(staging)
            destinations = []
            for name in ["kinematics.json", "textile.json", meta["file"]]:
                shutil.copyfile(folder / name, staged / name)
                destinations.append(
                    (staged / name, (bundle if name == meta["file"] else target) / name)
                )
            data["events"][actor] = {**meta, "motion_workflow": 1}
            (staged / "bundle.json").write_text(json.dumps(data, indent=2) + "\n")
            os.chmod(staged / "bundle.json", manifest.stat().st_mode & 0o777)
            for src, dst in destinations:
                os.replace(src, dst)
            os.replace(staged / "bundle.json", manifest)
    finally:
        os.close(lock)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene", type=Path)
    p.add_argument("action", choices=["triage", "fetch", "bake", "install", "promote"])
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--assets", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--review", type=Path, help="Review directory containing human_votes.json for promote")
    p.add_argument("--keep", action="append", help="Explicit actor IDs to keep during promote")
    p.add_argument("--top-k", type=int, default=2, help="Number of top human-ranked candidates to keep during promote")
    p.add_argument("--min-votes", type=int, default=3, help="Minimum blind human votes required before promote")
    p.add_argument("--dry-run", action="store_true", help="Preview promote actions without modifying bundle.json")
    p.add_argument("--actor", action="append")
    p.add_argument("--blender", default="blender")
    p.add_argument(
        "--studio",
        action="store_true",
        help="Also render side and front inspection views on an EGL worker",
    )
    args = p.parse_args()
    spec = json.loads(args.recipe.read_text())
    if args.action == "triage":
        from triage import check_diversity

        report = check_diversity(spec, scene_name=args.scene.name)
        print(json.dumps(report, indent=2))
        return
    if args.action == "promote":
        from triage import promote_from_votes

        review_dir = args.review or (args.scene / "motion/review")
        res = promote_from_votes(
            args.scene,
            spec,
            review_dir,
            keep=args.keep,
            top_k=args.top_k,
            min_votes=args.min_votes,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
        return
    if args.action == "fetch":
        if args.assets is None:
            p.error("fetch needs --assets")
        from cartwheel import fetch

        fetch(spec, args.assets)
        return
    if args.out is None:
        p.error("bake and install need --out")
    if args.action == "bake":
        from triage import check_diversity

        div = check_diversity(spec, scene_name=args.scene.name)
        print(
            f"[motion-workflow] diversity: {div['n_candidates']} candidates across "
            f"{div['unique_modes']} modes {div['modes']}, {div['unique_takes']} takes",
            flush=True,
        )
        for w in div["warnings"]:
            print(f"[motion-workflow] WARNING: {w}", flush=True)
    actors = args.actor or list(spec["candidates"])
    for actor in actors:
        candidate = spec["candidates"][actor]
        out = (args.out / actor).resolve()
        if args.action == "install":
            install(args.scene, out, spec, actor)
            continue
        if args.assets is None:
            args.assets = args.scene / "motion/inputs"
        out.mkdir(parents=True, exist_ok=True)
        if candidate["mode"] != "optical":
            from prepare import prepare

            prepare(args.scene, spec, candidate, args.assets, out / "native.npz")
        subprocess.run(
            [
                args.blender,
                "-b",
                "-t",
                "4",
                "--python-exit-code",
                "1",
                "-P",
                str(HERE / "bake.py"),
                "--",
                "--scene",
                str(args.scene.resolve()),
                "--recipe",
                str(args.recipe.resolve()),
                "--assets",
                str(args.assets.resolve()),
                "--out",
                str(out),
                "--actor",
                actor,
                "--python",
                sys.executable,
            ],
            check=True,
        )
        binary = out / f"actor_{actor}.bin"
        audit = out / "mesh_check.json"
        subprocess.run(
            [
                args.blender,
                "-b",
                str(resolve(args.scene, args.assets, spec["rig"]).resolve()),
                "-t",
                "3",
                "--python-exit-code",
                "1",
                "-P",
                str(HERE / "verify_layers.py"),
                "--",
                str(args.recipe.resolve()),
                str(binary),
                str(audit),
            ],
            check=True,
        )
        pairs = json.loads(audit.read_text())["pairs"]
        if any(pair["frames"] for pair in pairs.values()):
            raise ValueError(f"Packed garment intersections in {actor}: {pairs}")
        if args.studio:
            from studio import render

            meta = json.loads((out / "event_meta.json").read_text())
            render(
                binary,
                args.scene / "bundle" / meta["textures"]["albedo"],
                out / "kinematics.json",
                out / "studio.mp4",
            )


if __name__ == "__main__":
    main()
