#!/usr/bin/env python3
"""
soundscape.py — Declarative Scene Soundscape Builder & Native-Speed Audio Mastering Stage.

Builds dry, neutral-distance, seamlessly looping Web Audio stems from scenes/<scene>/soundscape.json
into scenes/<scene>/bundle/ without ever time-stretching broadband audio (zero atempo / WSOLA!).

Supported stem sources in soundscape.json:
  - "fal_elevenlabs_sfx": ElevenLabs Sound Effects v2 via fal.ai (FAL_API_KEY in .env) with loop=true
  - "wikimedia_pd":       Verified Public Domain / CC0 field recording from Wikimedia Commons API
  - "cc0_url":            Direct verified CC0 / Public Domain audio URL
  - "local":              Local raw recording under scenes/<scene>/audio_raw/

Usage:
  ./harness/scene soundscape <scene> [--only <id>] [--force] [--dry-run]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
UA = "OpenScenesSoundscape/1.0 (https://github.com/egeozin/open-scenes)"


def load_dotenv(path: Path):
    env = dict(os.environ)
    if path.exists():
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in env:
                env[k] = v
    return env


def resolve_wikimedia_url(file_title: str) -> tuple[str, str]:
    params = urllib.parse.urlencode({
        "action": "query",
        "titles": file_title,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "format": "json",
    })
    req = urllib.request.Request(
        f"https://commons.wikimedia.org/w/api.php?{params}",
        headers={"User-Agent": UA},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode())
    pages = (data.get("query") or {}).get("pages") or {}
    for p in pages.values():
        ii = (p.get("imageinfo") or [{}])[0]
        url = ii.get("url")
        lic = ((ii.get("extmetadata") or {}).get("LicenseShortName") or {}).get("value", "unknown")
        if url:
            if not any(tok in lic.upper() for tok in ("CC0", "PUBLIC DOMAIN", "PD")):
                raise RuntimeError(f"Refusing non-PD/CC0 Wikimedia file {file_title!r} (license={lic!r})")
            return url, lic
    raise RuntimeError(f"Wikimedia file not found: {file_title!r}")


def download_url(url: str, dst: Path):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as r:
        dst.write_bytes(r.read())


def generate_fal_elevenlabs_sfx(stem: dict, dst: Path, fal_key: str):
    if not fal_key:
        raise RuntimeError("FAL_API_KEY missing in environment / .env")
    payload = {
        "text": stem["prompt"],
        "duration_seconds": float(stem.get("duration_seconds", 14.0)),
        "prompt_influence": float(stem.get("prompt_influence", 0.55)),
        "loop": bool(stem.get("loop", True)),
        "output_format": "mp3_44100_128",
    }
    req = urllib.request.Request(
        "https://fal.run/fal-ai/elevenlabs/sound-effects/v2",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Key {fal_key}",
            "Content-Type": "application/json",
            "User-Agent": UA,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read().decode())
    audio_url = (resp.get("audio") or {}).get("url") or resp.get("url")
    if not audio_url:
        raise RuntimeError(f"fal ElevenLabs SFX response missing audio.url: {resp}")
    download_url(audio_url, dst)


def probe_audio(path: Path) -> dict:
    dur_out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    vol = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
    ).stderr
    mean_m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", vol)
    max_m = re.search(r"max_volume:\s*([-\d.]+)\s*dB", vol)
    return {
        "duration_s": round(float(dur_out), 3) if dur_out else 0.0,
        "mean_db": float(mean_m.group(1)) if mean_m else -99.0,
        "max_db": float(max_m.group(1)) if max_m else -99.0,
        "bytes": path.stat().st_size,
    }


def master_stem(src: Path, dst: Path, stem: dict):
    """Native-speed (1.0x, ZERO atempo!) EQ, normalization, and optional seamless acrossfade loop closure."""
    post = stem.get("post") or {}
    trim_start = post.get("trim_start_s")
    trim_dur = post.get("trim_dur_s")
    hp_hz = post.get("hp_hz", 55)
    lp_hz = post.get("lp_hz")
    xfade_s = float(post.get("loop_xfade_s", 0.0))
    target_i = float(post.get("target_lufs", -20.0))
    channels = int(post.get("channels", 1))

    with tempfile.TemporaryDirectory(prefix="sfx_master_") as td:
        tmp_clean = Path(td) / "clean.wav"
        af_parts = []
        if hp_hz:
            af_parts.append(f"highpass=f={hp_hz}:p=2")
        if lp_hz:
            af_parts.append(f"lowpass=f={lp_hz}:p=2")
        af_parts.append(f"loudnorm=I={target_i}:TP=-1.5:LRA=9")

        cmd = ["ffmpeg", "-v", "error", "-y"]
        if trim_start is not None:
            cmd += ["-ss", str(trim_start)]
        cmd += ["-i", str(src)]
        if trim_dur is not None:
            cmd += ["-t", str(trim_dur)]
        cmd += ["-ac", str(channels), "-ar", "48000", "-af", ",".join(af_parts), str(tmp_clean)]
        subprocess.run(cmd, check=True)

        # Optional seamless loop closure: fold the final xfade_s tail back onto the head via acrossfade
        # so looping in Web Audio AudioBufferSourceNode produces ZERO boundary click or jump!
        src_for_enc = tmp_clean
        if xfade_s > 0.05:
            info = probe_audio(tmp_clean)
            dur = info["duration_s"]
            if dur > xfade_s * 3.0:
                body_len = dur - xfade_s
                tmp_loop = Path(td) / "loop.wav"
                fc = (
                    f"[0:a]atrim=start=0:duration={body_len:.4f},asetpts=PTS-STARTPTS[body];"
                    f"[0:a]atrim=start={body_len:.4f}:duration={xfade_s:.4f},asetpts=PTS-STARTPTS[tail];"
                    f"[tail][body]acrossfade=d={xfade_s:.4f}:c1=tri:c2=tri[out]"
                )
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-i", str(tmp_clean),
                     "-filter_complex", fc, "-map", "[out]", "-ac", str(channels), "-ar", "48000", str(tmp_loop)],
                    check=True,
                )
                src_for_enc = tmp_loop

        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(src_for_enc),
             "-c:a", "libmp3lame", "-b:a", "128k", "-ar", "48000", "-ac", str(channels), str(dst)],
            check=True,
        )


def build_soundscape(scene_dir: Path, only: str | None = None, force: bool = False, dry_run: bool = False):
    spec_path = scene_dir / "soundscape.json"
    if not spec_path.exists():
        sys.exit(f"Missing {spec_path}. Create soundscape.json or run ./harness/scene init.")

    spec = json.loads(spec_path.read_text())
    env = load_dotenv(ROOT / ".env")
    fal_key = env.get("FAL_API_KEY", "")
    bundle_dir = scene_dir / "bundle"
    raw_dir = scene_dir / "audio_raw"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    stems = spec.get("stems") or []
    manifest = {
        "scene": spec.get("scene", scene_dir.name),
        "profile": spec.get("profile", "default"),
        "mic_chain": spec.get("mic_chain", {
            "hp_hz": 82, "presence_hz": 2150, "presence_db": 2.4, "rtsp_lp_hz": 6100,
        }),
        "stems": {},
    }

    for stem in stems:
        sid = stem["id"]
        out_path = bundle_dir / stem["file"]
        if only and sid != only:
            if out_path.exists():
                manifest["stems"][sid] = {
                    "file": stem["file"],
                    "source": stem.get("source"),
                    "license": stem.get("license", "generated"),
                    "acoustics": stem.get("acoustics") or {},
                    **probe_audio(out_path),
                }
            continue

        print(f"[soundscape] {sid} -> {out_path.relative_to(ROOT)} (source={stem['source']})")
        if dry_run:
            continue

        src_kind = stem["source"]
        raw_ext = ".ogg" if src_kind == "wikimedia_pd" else ".mp3"
        raw_path = raw_dir / f"{sid}_raw{raw_ext}"
        lic_resolved = stem.get("license", "generated" if src_kind.startswith("fal_") else "CC0/PD")

        if force or not out_path.exists():
            if force or not raw_path.exists():
                if src_kind == "fal_elevenlabs_sfx":
                    generate_fal_elevenlabs_sfx(stem, raw_path, fal_key)
                elif src_kind == "wikimedia_pd":
                    url, lic_resolved = resolve_wikimedia_url(stem["wikimedia_file"])
                    download_url(url, raw_path)
                elif src_kind == "cc0_url":
                    download_url(stem["url"], raw_path)
                elif src_kind == "local":
                    raw_path = raw_dir / stem["raw_file"]
                    if not raw_path.exists():
                        raise RuntimeError(f"Missing local raw stem: {raw_path}")
                else:
                    raise RuntimeError(f"Unknown stem source: {src_kind!r}")
            master_stem(raw_path, out_path, stem)

        stats = probe_audio(out_path)
        if stats["mean_db"] < -52.0 or stats["duration_s"] < 1.0:
            raise RuntimeError(f"Audio gate failed for {sid}: {stats}")
        print(f"  OK: {stats['duration_s']}s | mean={stats['mean_db']} dB | peak={stats['max_db']} dB | {stats['bytes']//1024} KB | {lic_resolved}")
        manifest["stems"][sid] = {
            "file": stem["file"],
            "source": src_kind,
            "license": lic_resolved,
            "acoustics": stem.get("acoustics") or {},
            **stats,
        }

    if not dry_run:
        m_path = bundle_dir / "soundscape_manifest.json"
        m_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[soundscape] wrote {m_path.relative_to(ROOT)} ({len(manifest['stems'])} stems)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir", type=Path)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    build_soundscape(args.scene_dir.resolve(), only=args.only, force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
