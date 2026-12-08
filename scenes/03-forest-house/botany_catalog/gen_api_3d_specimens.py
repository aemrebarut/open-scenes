#!/usr/bin/env python3
"""
Generate genuine 3D botanical hero specimen meshes using Tripo3D (v2.5) and FAL
(Trellis & Hunyuan3D-2) seeded directly from our real wild Northern Britain
reference photographs and studio specimen plates.

Outputs (saved locally & synced to GPU worker):
  scenes/03-forest-house/assets/api_3d/tripo/<subject_id>.glb
  scenes/03-forest-house/assets/api_3d/fal_trellis/<subject_id>.glb
  scenes/03-forest-house/assets/api_3d/fal_hunyuan/<subject_id>.glb
  scenes/03-forest-house/assets/api_3d/manifest.json
"""

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REF_DIR = ROOT / "scenes/03-forest-house/botany_catalog/references"
OUT_DIR = ROOT / "scenes/03-forest-house/assets/api_3d"
for sub in ("tripo", "fal_trellis", "fal_hunyuan"):
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)


def load_env():
    env = dict(os.environ)
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


ENV = load_env()
TRIPO_KEY = ENV.get("TRIPO_API_KEY", "")
FAL_KEY = ENV.get("FAL_API_KEY", "")


# 6 Hero Scottish Botanical Subjects for API 3D reconstruction benchmarks
SUBJECTS = [
    {
        "id": "broad_buckler_fern",
        "image": REF_DIR / "hero_broad_buckler_fern/real_01.jpg",
        "prompt": "Hyper-realistic wild Scottish Broad Buckler Fern (Dryopteris dilatata) rosette crown, arching bipinnate serrated fronds, dark wet glossy cuticle, scaly brown stipes, botanical specimen isolated on clean neutral studio background",
    },
    {
        "id": "sitka_spruce_sapling",
        "image": REF_DIR / "hero_sitka_spruce_sapling/real_01.jpg",
        "prompt": "Hyper-realistic young Scottish Sitka Spruce sapling (Picea sitchensis), 1.8m tall, tiered irregular radial branch whorls, dense sharp blue-green glaucous needles, wet reddish-brown scaly bark, botanical specimen",
    },
    {
        "id": "autumn_bracken",
        "image": REF_DIR / "hero_bracken_senescent/real_01.jpg",
        "prompt": "Hyper-realistic Scottish autumn senescent Bracken fern clump (Pteridium aquilinum), arching curled russet-brown and copper-amber dead and yellowing triangular fronds on wiry dark stems",
    },
    {
        "id": "feather_moss_cushion",
        "image": REF_DIR / "hero_feather_moss/real_01.jpg",
        "prompt": "Hyper-realistic wet Scottish woodland feather moss and Sphagnum moss cushion (Rhytidiadelphus loreus and Sphagnum) growing over damp dark schist rock with tiny protruding moss shoots and twigs",
    },
    {
        "id": "highland_heather_shrub",
        "image": REF_DIR / "hero_heather/real_01.jpg",
        "prompt": "Hyper-realistic wild Scottish Highland Heather dwarf shrub (Calluna vulgaris), gnarled woody branching stems, dense scale-like evergreen foliage and weathered late-autumn faded mauve-brown flower spikes",
    },
    {
        "id": "mossy_sitka_buttress",
        "image": REF_DIR / "hero_sitka_bark_buttress/real_02.jpg",
        "prompt": "Hyper-realistic base of mature Scottish Sitka Spruce trunk (Picea sitchensis) with flared buttress roots, deeply fissured wet reddish-grey flaky bark, thick green Hypnum moss cushions and foliose grey lichen",
    },
]


def http_req(url, method="GET", headers=None, data=None, timeout=60):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def download_bin(url, dst: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "InfiniteScenesBotany/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        dst.write_bytes(r.read())
    return dst.stat().st_size


def run_tripo(subj: dict) -> dict:
    sid = subj["id"]
    dst = OUT_DIR / "tripo" / f"{sid}.glb"
    if dst.exists() and dst.stat().st_size > 50_000:
        return {"provider": "tripo", "id": sid, "status": "cached", "file": str(dst.relative_to(ROOT)), "bytes": dst.stat().st_size}
    if not TRIPO_KEY:
        return {"provider": "tripo", "id": sid, "status": "skipped_no_key"}

    headers = {"Authorization": f"Bearer {TRIPO_KEY}", "Content-Type": "application/json"}
    try:
        # Text-to-model v2.5 with pbr=True and high texture quality for clean isolated botanical specimens
        payload = json.dumps({
            "type": "text_to_model",
            "model_version": "v2.5-20250123",
            "prompt": subj["prompt"],
            "texture": True,
            "pbr": True,
            "texture_quality": "detailed",
        }).encode("utf-8")
        res = http_req("https://api.tripo3d.ai/v2/openapi/task", method="POST", headers=headers, data=payload)
        task_id = res.get("data", {}).get("task_id")
        if not task_id:
            return {"provider": "tripo", "id": sid, "status": "submit_error", "detail": str(res)[:300]}

        t0 = time.time()
        while time.time() - t0 < 420:
            time.sleep(6)
            st = http_req(f"https://api.tripo3d.ai/v2/openapi/task/{task_id}", headers={"Authorization": f"Bearer {TRIPO_KEY}"})
            d = st.get("data", {})
            status = d.get("status")
            if status == "success":
                out = d.get("output", {})
                glb_url = out.get("pbr_model") or out.get("model") or out.get("base_model")
                if not glb_url:
                    return {"provider": "tripo", "id": sid, "status": "no_glb_url", "detail": str(out)[:240]}
                sz = download_bin(glb_url, dst)
                return {"provider": "tripo", "id": sid, "status": "ok", "file": str(dst.relative_to(ROOT)), "bytes": sz, "task_id": task_id}
            if status in ("failed", "cancelled", "unknown"):
                return {"provider": "tripo", "id": sid, "status": status, "detail": str(d)[:240]}
        return {"provider": "tripo", "id": sid, "status": "timeout"}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")[:300]
        return {"provider": "tripo", "id": sid, "status": f"http_{e.code}", "detail": body}
    except Exception as e:
        return {"provider": "tripo", "id": sid, "status": "error", "detail": str(e)[:240]}


def fal_submit_and_poll(endpoint: str, payload: dict, timeout_s: int = 420):
    headers = {"Authorization": f"Key {FAL_KEY}", "Content-Type": "application/json"}
    sub = http_req(f"https://queue.fal.run/{endpoint}", method="POST", headers=headers, data=json.dumps(payload).encode("utf-8"))
    status_url = sub.get("status_url")
    resp_url = sub.get("response_url")
    if not status_url or not resp_url:
        return sub
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(5)
        st = http_req(status_url, headers={"Authorization": f"Key {FAL_KEY}"})
        s = st.get("status")
        if s == "COMPLETED":
            return http_req(resp_url, headers={"Authorization": f"Key {FAL_KEY}"})
        if s in ("FAILED", "CANCELLED"):
            return {"error": s, "detail": st}
    return {"error": "timeout"}


def img_to_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def run_fal_trellis(subj: dict) -> dict:
    sid = subj["id"]
    dst = OUT_DIR / "fal_trellis" / f"{sid}.glb"
    if dst.exists() and dst.stat().st_size > 50_000:
        return {"provider": "fal_trellis", "id": sid, "status": "cached", "file": str(dst.relative_to(ROOT)), "bytes": dst.stat().st_size}
    if not FAL_KEY or not subj["image"].exists():
        return {"provider": "fal_trellis", "id": sid, "status": "skipped"}
    try:
        res = fal_submit_and_poll("fal-ai/trellis", {
            "image_url": img_to_data_uri(subj["image"]),
            "texture_size": 2048,
            "mesh_simplify": 0.90,
            "ss_guidance_strength": 7.5,
            "slat_guidance_strength": 3.5,
        })
        glb_url = (res.get("model_mesh") or {}).get("url")
        if not glb_url:
            return {"provider": "fal_trellis", "id": sid, "status": "no_glb", "detail": str(res)[:240]}
        sz = download_bin(glb_url, dst)
        return {"provider": "fal_trellis", "id": sid, "status": "ok", "file": str(dst.relative_to(ROOT)), "bytes": sz}
    except urllib.error.HTTPError as e:
        return {"provider": "fal_trellis", "id": sid, "status": f"http_{e.code}", "detail": e.read().decode("utf-8", errors="ignore")[:240]}
    except Exception as e:
        return {"provider": "fal_trellis", "id": sid, "status": "error", "detail": str(e)[:240]}


def run_fal_hunyuan(subj: dict) -> dict:
    sid = subj["id"]
    dst = OUT_DIR / "fal_hunyuan" / f"{sid}.glb"
    if dst.exists() and dst.stat().st_size > 50_000:
        return {"provider": "fal_hunyuan", "id": sid, "status": "cached", "file": str(dst.relative_to(ROOT)), "bytes": dst.stat().st_size}
    if not FAL_KEY or not subj["image"].exists():
        return {"provider": "fal_hunyuan", "id": sid, "status": "skipped"}
    try:
        res = fal_submit_and_poll("fal-ai/hunyuan3d/v2", {
            "input_image_url": img_to_data_uri(subj["image"]),
            "textured_mesh": True,
            "octree_resolution": 384,
        })
        glb_url = (res.get("model_mesh") or {}).get("url")
        if not glb_url:
            return {"provider": "fal_hunyuan", "id": sid, "status": "no_glb", "detail": str(res)[:240]}
        sz = download_bin(glb_url, dst)
        return {"provider": "fal_hunyuan", "id": sid, "status": "ok", "file": str(dst.relative_to(ROOT)), "bytes": sz}
    except urllib.error.HTTPError as e:
        return {"provider": "fal_hunyuan", "id": sid, "status": f"http_{e.code}", "detail": e.read().decode("utf-8", errors="ignore")[:240]}
    except Exception as e:
        return {"provider": "fal_hunyuan", "id": sid, "status": "error", "detail": str(e)[:240]}


def main():
    results = []
    jobs = []
    with ThreadPoolExecutor(max_workers=9) as ex:
        for s in SUBJECTS:
            jobs.append(ex.submit(run_tripo, s))
            jobs.append(ex.submit(run_fal_trellis, s))
            jobs.append(ex.submit(run_fal_hunyuan, s))
        for fut in as_completed(jobs):
            r = fut.result()
            results.append(r)
            print(f"[{r.get('provider')}] {r.get('id')}: {r.get('status')} ({r.get('bytes', 0)} B) {r.get('detail', '')}")

    manifest = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "assets": results}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    ok = sum(1 for r in results if r.get("status") in ("ok", "cached"))
    print(f"Done: {ok}/{len(results)} 3D botanical API assets ready.")


if __name__ == "__main__":
    main()
