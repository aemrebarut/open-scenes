#!/usr/bin/env python3
"""Curate a strictly observer-isolated wild UK/Scotland Dryopteris dilatata dataset.

Splits into:
  - train/       (30 independent observers)
  - val_promote/ (15 independent observers — private hillclimbing promotion gate)
  - test_sealed/ (15 independent observers — sealed until post-hillclimb)

Saves attribution metadata in dataset_manifest.json and builds contact sheets
for direct human/director visual inspection.
"""
import json
import math
import time
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

OUT = Path(__file__).resolve().parent / "dataset"
SPLITS = [("train", 30), ("val_promote", 15), ("test_sealed", 15)]
TOTAL_NEEDED = sum(n for _, n in SPLITS)
HEADERS = {"User-Agent": "open-scenes-botany-research/2.0"}


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def download_photo(url: str, dst: Path) -> tuple[int, int] | None:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read()
        dst.write_bytes(raw)
        with Image.open(dst) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if min(w, h) < 500:
                dst.unlink(missing_ok=True)
                return None
            im.save(dst, "JPEG", quality=93)
            return (w, h)
    except Exception:
        dst.unlink(missing_ok=True)
        return None


def make_contact_sheet(paths: list[Path], out_path: Path, cols: int = 6, tile: int = 256):
    if not paths:
        return
    rows = math.ceil(len(paths) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * tile), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, p in enumerate(paths):
        r, c = divmod(i, cols)
        try:
            with Image.open(p) as im:
                im = ImageOps.fit(im.convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
            sheet.paste(im, (c * tile, r * tile))
            draw.rectangle([c * tile, r * tile, c * tile + 110, r * tile + 20], fill=(0, 0, 0))
            draw.text((c * tile + 4, r * tile + 3), p.stem[:16], fill=(240, 240, 240))
        except Exception:
            pass
    sheet.save(out_path, "JPEG", quality=90)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Place 6857 = United Kingdom (verified 2,772 research-grade Dryopteris dilatata obs).
    # Prioritize Scotland / Northern England observations first, then rest of GB.
    candidates = []
    seen_users = set()
    for page in range(1, 9):
        if len(candidates) >= TOTAL_NEEDED * 2:
            break
        url = (
            "https://api.inaturalist.org/v1/observations"
            "?taxon_name=Dryopteris+dilatata&place_id=6857"
            "&quality_grade=research&photos=true"
            f"&per_page=40&page={page}&order_by=votes"
        )
        data = fetch_json(url)
        for obs in data.get("results", []):
            user = obs.get("user", {}).get("login")
            if not user or user in seen_users:
                continue
            photos = [
                p for p in (obs.get("photos") or [])
                if p.get("url") and p.get("license_code") in ("cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa")
            ]
            if not photos:
                continue
            seen_users.add(user)
            place = obs.get("place_guess") or ""
            tag = "scotland" if "scotland" in place.lower() else ("north_uk" if any(k in place.lower() for k in ("cumbria", "yorkshire", "northumberland", "lancashire", "lake district", "wales", "highland")) else "uk")
            best_photos = [
                {
                    "id": p["id"],
                    "url": p["url"].replace("square", "large"),
                    "license": p.get("license_code"),
                    "attribution": p.get("attribution"),
                }
                for p in photos[:2]
            ]
            candidates.append({
                "obs_id": obs["id"],
                "observer": user,
                "region_tag": tag,
                "place_guess": place,
                "observed_on": obs.get("observed_on") or "",
                "photos": best_photos,
            })
        time.sleep(0.3)
    # Sort so Scotland & Northern UK come first, while preserving vote order within region
    rank = {"scotland": 0, "north_uk": 1, "uk": 2}
    candidates.sort(key=lambda c: rank[c["region_tag"]])

    print(f"Collected {len(candidates)} unique-observer research-grade candidates")

    # Deterministic interleaved assignment across splits so Scotland/UK ratio is balanced
    manifest = {"species": "Dryopteris dilatata", "splits": {k: [] for k, _ in SPLITS}}
    split_order = []
    # 2 train, 1 val, 1 test repeating cycle
    counts = {k: 0 for k, _ in SPLITS}
    targets = dict(SPLITS)

    def next_split():
        for name in ["train", "val_promote", "test_sealed"]:
            pass
        # Weighted round robin proportional to target
        ratios = [(counts[k] / targets[k], k) for k in targets if counts[k] < targets[k]]
        if not ratios:
            return None
        ratios.sort()
        return ratios[0][1]

    for cand in candidates:
        sp = next_split()
        if sp is None:
            break
        sp_dir = OUT / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        idx = counts[sp] + 1
        saved = []
        for pi, ph in enumerate(cand["photos"]):
            fname = f"dd_{sp[:3]}_{idx:02d}_p{pi}.jpg"
            dst = sp_dir / fname
            dims = download_photo(ph["url"], dst)
            if dims is not None:
                saved.append({
                    "file": f"{sp}/{fname}",
                    "photo_id": ph["id"],
                    "width": dims[0],
                    "height": dims[1],
                    "license": ph["license"],
                    "attribution": ph["attribution"],
                    "url": ph["url"],
                })
        if not saved:
            continue
        counts[sp] += 1
        manifest["splits"][sp].append({
            "crown_id": f"dd_{sp[:3]}_{idx:02d}",
            "obs_id": cand["obs_id"],
            "observer": cand["observer"],
            "region_tag": cand["region_tag"],
            "place_guess": cand["place_guess"],
            "observed_on": cand["observed_on"],
            "images": saved,
        })
        print(f"  [{sp:11s}] {idx:02d}/{targets[sp]} obs={cand['obs_id']} user={cand['observer']} ({cand['region_tag']}) imgs={len(saved)}")

    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    for sp, _ in SPLITS:
        imgs = sorted((OUT / sp).glob("*.jpg"))
        make_contact_sheet(imgs, OUT / f"contact_{sp}.jpg")
        print(f"Split {sp}: {len(manifest['splits'][sp])} crowns, {len(imgs)} images -> contact_{sp}.jpg")


if __name__ == "__main__":
    main()
