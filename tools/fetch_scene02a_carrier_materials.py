#!/usr/bin/env python3
"""Fetches & decomposes real PBR material packs for the 02A Autonomous Carrier:
  1. Marso Studio I2M (POST /pbr/execute/image) on dedicated A3 anodized graphite & satin composite swatches
  2. AmbientCG CC0 2K-PNG scanned PBR packs (Metal046B anodized dark metal, Metal038 brushed aluminum,
     Metal009 forged gunmetal, Rubber004 vulcanized rubber)
Caches everything under scenes/02a-night-laundry/assets/materials/ so rebuilds never re-spend credits."""
import io
import json
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAT_ROOT = ROOT / "scenes" / "02a-night-laundry" / "assets" / "materials"
MAT_ROOT.mkdir(parents=True, exist_ok=True)


def load_env():
    env = {}
    ep = ROOT / ".env"
    if ep.exists():
        for line in ep.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = v.strip("\"'")
    return env


def api_req(url, key, method="GET", body=None, extra_headers=None):
    headers = {"Authorization": f"Bearer {key}", "User-Agent": "open-scenes/1.0"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode("utf-8"))


def run_marso_pbr(name: str, src_path: Path, key: str):
    out_dir = MAT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "albedo.png").exists() and (out_dir / "normal.png").exists() and (out_dir / "roughness.png").exists():
        print(f"[MARSO] Cached {name} -> {out_dir}")
        return out_dir
    raw = src_path.read_bytes()
    base = "https://api.marso.app/api/public/v1"
    up = api_req(f"{base}/uploads", key, "POST", {"filename": src_path.name, "size_bytes": len(raw)})
    asset_id = up["asset_id"]
    put_req = urllib.request.Request(up["upload_url"], data=raw, headers=up.get("headers", {}), method="PUT")
    with urllib.request.urlopen(put_req, timeout=60) as r:
        assert r.status in (200, 201, 204), f"PUT failed: {r.status}"
    for _ in range(30):
        st = api_req(f"{base}/uploads/{asset_id}", key)
        if st.get("status") == "ready":
            break
        time.sleep(1.5)
    print(f"[MARSO] Uploaded {name} ({asset_id}), starting PBR I2M...")
    ex = api_req(f"{base}/pbr/execute/image", key, "POST", {"asset_id": asset_id, "options": {"displacement": True}})
    ex_id = ex["execution_id"]
    for _ in range(90):
        res = api_req(f"{base}/pbr/executions/{ex_id}", key)
        status = res.get("status")
        if status in ("SUCCEEDED", "PARTIAL_SUCCEEDED", "FAILED", "CANCELED"):
            print(f"[MARSO] {name} execution {ex_id} -> {status}")
            if status not in ("SUCCEEDED", "PARTIAL_SUCCEEDED"):
                raise RuntimeError(f"Marso failed for {name}: {res}")
            assets = res.get("pbr_material_assets", {})
            for k, info in assets.items():
                pass_name = k.split("/")[-1]
                dl = info.get("download_url")
                if not dl:
                    continue
                req = urllib.request.Request(dl, headers={"User-Agent": "open-scenes/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    (out_dir / f"{pass_name}.png").write_bytes(resp.read())
                print(f"  saved {name}/{pass_name}.png")
            return out_dir
        time.sleep(2.5)
    raise TimeoutError(f"Marso timed out on {name}")


def fetch_ambientcg(asset_id: str, out_name: str):
    out_dir = MAT_ROOT / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "Color.png").exists() and (out_dir / "NormalGL.png").exists():
        print(f"[AmbientCG] Cached {out_name}")
        return out_dir
    url = f"https://ambientcg.com/get?file={asset_id}_2K-PNG.zip"
    print(f"[AmbientCG] Downloading {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        zbytes = r.read()
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        for member in zf.namelist():
            low = member.lower()
            if not low.endswith(".png"):
                continue
            for key_tag in ["Color", "NormalGL", "Roughness", "Metalness", "AmbientOcclusion", "Displacement"]:
                if f"_{key_tag}." in member:
                    (out_dir / f"{key_tag}.png").write_bytes(zf.read(member))
                    print(f"  extracted {out_name}/{key_tag}.png")
    return out_dir


def main():
    env = load_env()
    key = env.get("MARSO_API_KEY", "")

    # 1. Optional custom graphite swatch URL (set CARRIER_GRAPHITE_PLATE_URL in .env)
    g_dir = MAT_ROOT / "carrier_anodized_graphite"
    g_dir.mkdir(parents=True, exist_ok=True)
    g_src = g_dir / "source_plate.png"
    g_url = env.get("CARRIER_GRAPHITE_PLATE_URL", "")
    if g_url and not g_src.exists():
        req = urllib.request.Request(g_url, headers={"User-Agent": "open-scenes/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            g_src.write_bytes(r.read())
        print(f"Downloaded {g_src}")

    s_dir = MAT_ROOT / "carrier_satin_composite"
    s_dir.mkdir(parents=True, exist_ok=True)
    s_src = s_dir / "source_plate.jpg"
    s_art = Path(str(Path(__file__).resolve().parents[1] / "scratch"))
    if s_art.exists() and not s_src.exists():
        shutil.copy2(s_art, s_src)

    # 2. Fetch authentic 2K-PNG AmbientCG CC0 scanned PBR packs
    for aid, name in [
        ("Metal046B", "acg_anodized_dark_metal"),
        ("Metal038", "acg_brushed_aluminum"),
        ("Metal009", "acg_forged_gunmetal"),
        ("Rubber004", "acg_tire_rubber"),
    ]:
        fetch_ambientcg(aid, name)

    # 3. Decompose true Marso Studio PBR maps on our A3 anodized graphite & satin composite plates
    if key:
        run_marso_pbr("carrier_anodized_graphite", g_src, key)
        if s_src.exists():
            run_marso_pbr("carrier_satin_composite", s_src, key)

    print("ALL 02A CARRIER PBR PACKS READY!")


if __name__ == "__main__":
    main()
