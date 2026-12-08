#!/usr/bin/env python3
"""
Fetch real, botanist-verified, CC-licensed field & macro photographs of endemic
Northern Britain / Scotland woodland flora from iNaturalist (Research Grade, UK/Scotland)
and Wikimedia Commons for ground-truth visual & quantitative comparison in the botany harness.

Outputs:
  scenes/03-forest-house/botany_catalog/references/<subject_id>/real_01.jpg .. real_06.jpg
  scenes/03-forest-house/botany_catalog/references/manifest.json
"""

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "scenes/03-forest-house/botany_catalog/references"
OUT_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "OpenScenesBotanyResearch/1.0 (https://github.com/egeozin/open-scenes; botanical reference dataset)"

# Stratified 7-Layer Northern Britain species & hero benchmark subjects
TARGETS = [
    # Hero benchmark subjects (matching our 100+ experiment matrix)
    ("hero_broad_buckler_fern", "Dryopteris dilatata", "Layer 3 — Fern (Broad Buckler Fern)", "frond macro wet woodland"),
    ("hero_lady_fern", "Athyrium filix-femina", "Layer 3 — Fern (Lady Fern)", "finely divided pinnae"),
    ("hero_bracken_senescent", "Pteridium aquilinum", "Layer 3 — Fern (Autumn Bracken)", "autumn russet fronds"),
    ("hero_sitka_spruce_sapling", "Picea sitchensis", "Layer 5/6 — Conifer (Sitka Spruce)", "needles twigs bark whorls"),
    ("hero_sitka_bark_buttress", "Picea sitchensis", "Layer 6 — Mature Bark & Root Flare", "trunk bark moss", "wikimedia_bark"),
    ("hero_feather_moss", "Rhytidiadelphus loreus", "Layer 1 — Bryophyte (Little Shaggy-Moss / Feather Moss)", "wet forest cushion"),
    ("hero_sphagnum_moss", "Sphagnum palustre", "Layer 1 — Bryophyte (Blunt-Leaved Bog Moss)", "wet capitula cushion"),
    ("hero_purple_moor_grass", "Molinia caerulea", "Layer 2 — Graminoid (Purple Moor-Grass)", "autumn tussock blades"),
    ("hero_common_bent_grass", "Agrostis capillaris", "Layer 2 — Graminoid (Common Bent)", "woodland verge blades"),
    ("hero_soft_rush", "Juncus effusus", "Layer 2 — Graminoid (Soft Rush)", "wet peat tussock culms"),
    ("hero_heather", "Calluna vulgaris", "Layer 4 — Dwarf Shrub (Heather)", "woody stems tiny leaves"),
    ("hero_bilberry", "Vaccinium myrtillus", "Layer 4 — Dwarf Shrub (Bilberry / Blaeberry)", "angular green stems"),
    ("hero_silver_birch", "Betula pendula", "Layer 6 — Broadleaf Canopy (Silver Birch)", "peeling white bark lenticels"),
    ("hero_bramble", "Rubus fruticosus", "Layer 4 — Scramble Shrub (Bramble)", "wet arching canes"),
    ("hero_wood_sorrel", "Oxalis acetosella", "Layer 2 — Woodland Herb (Wood Sorrel)", "trifoliate leaves on moss"),
    ("hero_common_polypody", "Polypodium vulgare", "Layer 3 — Epiphytic Fern (Common Polypody)", "mossy stone wall & roof"),
    ("hero_lichen_bark", "Parmelia saxatilis", "Layer 1 — Lichen (Crottle Foliose Lichen)", "wet stone & spruce bark"),
    ("hero_foxglove", "Digitalis purpurea", "Layer 2/3 — Woodland Margin (Foxglove)", "basal rosette leaves"),
    ("hero_stinging_nettle", "Urtica dioica", "Layer 2/3 — Disturbed Margin (Nettle)", "serrate leaves"),
    ("hero_hard_fern", "Struthiopteris spicant", "Layer 3 — Evergreen Fern (Hard Fern)", "leathery pinnate fronds"),
    ("hero_rowan", "Sorbus aucuparia", "Layer 5/6 — Highland Understory Tree (Rowan)", "pinnate leaves berries"),
    ("hero_scottish_woodland_floor", "Scottish spruce woodland floor moss fern", "Layer 0 — Peat / Duff / Rock / Track", "wet forest floor", "wikimedia_scene"),
]


def http_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_image(url: str, dst: Path, min_dim: int = 480) -> tuple[int, int] | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(data)
        with Image.open(tmp) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if min(w, h) < min_dim:
                tmp.unlink(missing_ok=True)
                return None
            # Cap max side to 1600px to keep disk clean while preserving macro sharpness
            if max(w, h) > 1600:
                scale = 1600.0 / max(w, h)
                im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                w, h = im.size
            im.save(dst, "JPEG", quality=93)
        tmp.unlink(missing_ok=True)
        return (w, h)
    except Exception:
        return None


def fetch_inaturalist(taxon_name: str, count: int = 4, autumn_bias: bool = False) -> list[dict]:
    """Fetch research-grade UK/Scotland wild photos from iNaturalist."""
    # place_id=6857 is United Kingdom (includes Scotland, Northern England, Wales)
    params = {
        "taxon_name": taxon_name,
        "place_id": "6857",
        "quality_grade": "research",
        "photos": "true",
        "photo_license": "cc0,cc-by,cc-by-sa",
        "per_page": "16",
        "order_by": "votes",
    }
    if autumn_bias:
        params["month"] = "9,10,11"
    url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(params)
    try:
        data = http_json(url)
    except Exception as e:
        print(f"  [iNat err {taxon_name}]: {e}")
        return []
    out = []
    seen = set()
    for obs in data.get("results", []):
        for ph in obs.get("photos", []):
            u = ph.get("url", "")
            if not u:
                continue
            # Upgrade square/medium URL to large (1024px)
            u_large = u.replace("/square.", "/large.").replace("/medium.", "/large.").replace("/small.", "/large.")
            if u_large in seen:
                continue
            seen.add(u_large)
            out.append({
                "source": "iNaturalist",
                "url": u_large,
                "page_url": obs.get("uri", ""),
                "license": ph.get("license_code", "cc-by"),
                "attribution": ph.get("attribution", ""),
                "place": obs.get("place_guess", "United Kingdom"),
                "observed_on": obs.get("observed_on", ""),
            })
            if len(out) >= count * 2:
                return out
    return out


def fetch_wikimedia(query: str, count: int = 4) -> list[dict]:
    """Fetch high-res real photos from Wikimedia Commons."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": str(count * 3),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1400",
        "format": "json",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    try:
        data = http_json(url)
    except Exception as e:
        print(f"  [Wiki err {query}]: {e}")
        return []
    pages = list(data.get("query", {}).get("pages", {}).values())
    out = []
    for p in pages:
        infos = p.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png"):
            continue
        title = p.get("title", "").lower()
        # Reject botanical drawings, maps, diagrams, herbarium sheets
        if any(bad in title for bad in ("illustration", "drawing", "map", "range", "distribution", "herbarium", "diagram", "svg", "coat", "stamp", "logo")):
            continue
        w = info.get("width", 0)
        h = info.get("height", 0)
        if min(w, h) < 600:
            continue
        img_url = info.get("thumburl") or info.get("url")
        meta = info.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "CC")
        artist = meta.get("Artist", {}).get("value", "")[:120]
        out.append({
            "source": "Wikimedia Commons",
            "url": img_url,
            "page_url": info.get("descriptionurl", ""),
            "license": lic,
            "attribution": artist,
            "place": "Northern Britain / Europe",
            "title": p.get("title", ""),
        })
        if len(out) >= count * 2:
            break
    return out


def main():
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "region": "Northern Britain / Southwest Scotland",
        "purpose": "Real ground-truth wild botanical photographs for harness side-by-side comparison and quantitative visual realism judging.",
        "subjects": {},
    }

    board_tiles = []

    for item in TARGETS:
        sid = item[0]
        taxon = item[1]
        layer_label = item[2]
        notes = item[3]
        mode = item[4] if len(item) > 4 else "inat"

        sdir = OUT_DIR / sid
        sdir.mkdir(parents=True, exist_ok=True)
        existing = sorted(sdir.glob("real_*.jpg"))
        saved = []

        if len(existing) >= 4:
            print(f"[SKIP] {sid}: already has {len(existing)} real photos")
            for p in existing:
                with Image.open(p) as im:
                    saved.append({"file": str(p.relative_to(ROOT)), "size": list(im.size), "source": "cached"})
        else:
            print(f"[FETCH] {sid} ({taxon}) ...")
            candidates = []
            if mode == "wikimedia_bark":
                candidates = fetch_wikimedia("Picea sitchensis bark trunk Scotland", count=5)
                candidates += fetch_wikimedia("Picea sitchensis bark", count=4)
            elif mode == "wikimedia_scene":
                candidates = fetch_wikimedia("Scottish spruce forest floor moss ferns", count=5)
                candidates += fetch_wikimedia("Sitka spruce forest Scotland wet", count=5)
            else:
                autumn = ("bracken" in sid or "moor_grass" in sid)
                candidates = fetch_inaturalist(taxon, count=4, autumn_bias=autumn)
                if len(candidates) < 4:
                    candidates += fetch_inaturalist(taxon, count=4, autumn_bias=False)
                if len(candidates) < 4:
                    candidates += fetch_wikimedia(taxon, count=4)

            idx = 1
            for cand in candidates:
                if idx > 4:
                    break
                dst = sdir / f"real_{idx:02d}.jpg"
                dims = download_image(cand["url"], dst)
                if dims:
                    rec = dict(cand)
                    rec["file"] = str(dst.relative_to(ROOT))
                    rec["size"] = list(dims)
                    saved.append(rec)
                    idx += 1
                time.sleep(0.15)
            print(f"  -> saved {len(saved)} real photos for {sid}")

        manifest["subjects"][sid] = {
            "taxon": taxon,
            "layer": layer_label,
            "anatomy_notes": notes,
            "photos": saved,
        }
        if saved:
            board_tiles.append((sid, taxon, layer_label, ROOT / saved[0]["file"]))

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest with {len(manifest['subjects'])} subjects.")

    # Build a clean bordered contact sheet of all downloaded real reference photos
    if board_tiles:
        cols = 4
        tw, th, pad, header = 380, 270, 12, 34
        rows = (len(board_tiles) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + header) + (rows + 1) * pad), (18, 20, 22))
        draw = ImageDraw.Draw(canvas)
        for i, (sid, taxon, layer_label, path) in enumerate(board_tiles):
            r, c = divmod(i, cols)
            x0 = pad + c * (tw + pad)
            y0 = pad + r * (th + header + pad)
            try:
                im = ImageOps.fit(Image.open(path).convert("RGB"), (tw, th), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0))
                draw.rectangle((x0, y0 + th, x0 + tw, y0 + th + header), fill=(26, 30, 34))
                draw.text((x0 + 8, y0 + th + 4), f"{sid} ({taxon})", fill=(235, 242, 245))
                draw.text((x0 + 8, y0 + th + 18), layer_label, fill=(155, 190, 165))
            except Exception as e:
                print(f"Tile error {sid}: {e}")
        board_path = OUT_DIR / "real_references_board.jpg"
        canvas.save(board_path, "JPEG", quality=92)
        print(f"Saved visual contact sheet: {board_path}")


if __name__ == "__main__":
    main()
