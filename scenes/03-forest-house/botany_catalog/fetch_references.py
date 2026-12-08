#!/usr/bin/env python3
"""Download real reference photographs for the Scene 03 botanical catalog.

Reads catalog_spec.json and experiments_matrix.json (same folder) and saves openly
licensed photographs into references/<id>/, with references/catalog_manifest.json
recording source, author and licence for every file. It does not touch
references/manifest.json or the hero_* folders written by fetch_real_references.py.

    python3 fetch_references.py                    # everything
    python3 fetch_references.py --ids l3_dryopteris_dilatata S1_buckler_fern
    python3 fetch_references.py --per-source 6 --dry-run

Only the standard library is used. Photographs are for judging renders against;
they are not part of any shipped bundle.
"""
import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE / "references"
UA = "botany-reference-fetch/1.0 (python-urllib)"
OPEN = re.compile(r"^(cc0|cc[- ]by(?![- ]n)|public domain|pd\b)", re.I)
MIN_EDGE = 1600


def get_json(url, params=None):
    if params:
        url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    host = urllib.parse.urlparse(url).netloc
    for wait in (0, 8, 25, 60):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503):
                raise RuntimeError(f"{host}: HTTP {e.code}") from e
            retry = e.headers.get("Retry-After")
            if retry and retry.isdigit():
                time.sleep(min(int(retry), 120))
    raise RuntimeError(f"{host}: still rate-limited or failing after 4 tries")


def strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


def commons(query, limit):
    """Wikimedia Commons file search. Yields candidate dicts."""
    data = get_json("https://commons.wikimedia.org/w/api.php", {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 50,
        "gsrsearch": query + " filetype:bitmap", "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiurlwidth": 2400,
    })
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    n = 0
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata") or {}
        lic = (meta.get("LicenseShortName") or {}).get("value", "")
        if not OPEN.match(lic) or max(ii.get("width", 0), ii.get("height", 0)) < MIN_EDGE:
            continue
        yield {"source": "wikimedia_commons", "query": query, "url": ii.get("thumburl") or ii.get("url"),
               "page": ii.get("descriptionurl"), "author": strip_html((meta.get("Artist") or {}).get("value")),
               "licence": lic, "taken": strip_html((meta.get("DateTimeOriginal") or {}).get("value")),
               "title": p.get("title")}
        n += 1
        if n >= limit:
            return


def commons_relaxed(query, limit):
    """Commons matches every word, so a long query often finds nothing. Shorten it
    from the right (never below two words) until enough photos are found."""
    words, n, seen = query.split(), 0, set()
    while len(words) >= 2 and n < limit:
        for item in commons(" ".join(words), limit - n):
            if item["url"] not in seen:
                seen.add(item["url"])
                n += 1
                yield item
        words = words[:-1]
        if n < limit and len(words) >= 2:
            time.sleep(1.5)


def inaturalist(spec, limit):
    n = 0
    tries = [(nm, w) for w in ("box", "wide") for nm in [spec["params"]["taxon_name"]] + spec.get("synonyms", [])]
    for name, attempt in tries:
        params = dict(spec["params"], taxon_name=name)
        if attempt == "wide":
            params.update({"swlat": 49.8, "swlng": -10.7, "nelat": 60.9, "nelng": 1.8})
        data = get_json(spec["endpoint"], params)
        for obs in data.get("results", []):
            for ph in obs.get("photos", [])[:1]:
                lic = (ph.get("license_code") or "").replace("-", " ")
                dims = ph.get("original_dimensions") or {}
                if not OPEN.match(lic) or max(dims.get("width", 0), dims.get("height", 0)) < MIN_EDGE:
                    continue
                loc = (obs.get("location") or ",").split(",")
                yield {"source": "inaturalist", "query": params["taxon_name"] + (" (Britain and Ireland)" if attempt == "wide" else ""),
                       "url": ph["url"].replace("square", "original"), "page": obs.get("uri"),
                       "author": ph.get("attribution"), "licence": ph.get("license_code"),
                       "taken": obs.get("observed_on"), "lat": loc[0], "lng": loc[-1],
                       "title": (obs.get("taxon") or {}).get("name")}
                n += 1
                if n >= limit:
                    return
        if n >= max(2, limit // 2):
            return


def gbif(spec, limit):
    key = get_json(spec["resolve"]).get("usageKey")
    if not key:
        return
    data = get_json(spec["occurrence_search"].replace("{usageKey}", str(key)))
    n = 0
    for occ in data.get("results", []):
        if occ.get("datasetKey") == "50c9509d-22c7-4a22-a47d-8c48425ef4a7":
            continue  # iNaturalist research-grade dataset; already covered directly
        for m in occ.get("media", [])[:1]:
            lic = (m.get("license") or "").lower()
            if not ("publicdomain" in lic or "/by/" in lic or "/by-sa/" in lic) or not m.get("identifier"):
                continue
            yield {"source": "gbif", "query": f"taxonKey={key}", "url": m["identifier"],
                   "page": f"https://www.gbif.org/occurrence/{occ.get('key')}", "author": m.get("rightsHolder") or m.get("creator"),
                   "licence": m.get("license"), "taken": occ.get("eventDate"),
                   "lat": occ.get("decimalLatitude"), "lng": occ.get("decimalLongitude"), "title": occ.get("scientificName")}
            n += 1
            if n >= limit:
                return


def download(item, folder, dry):
    name = hashlib.sha1(item["url"].encode()).hexdigest()[:16]
    ext = Path(urllib.parse.urlparse(item["url"]).path).suffix.lower()
    ext = ext if ext in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff") else ".jpg"
    path = folder / f"{item['source']}_{name}{ext}"
    item["file"] = str(path.relative_to(HERE))
    if dry or path.exists():
        return True
    folder.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(item["url"], headers={"User-Agent": UA})
    err = None
    for wait in (0, 10, 30):  # upload.wikimedia.org rate-limits bursts with HTTP 429
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                blob = r.read()
            if len(blob) < 20000:
                return False
            path.write_bytes(blob)
            return True
        except urllib.error.HTTPError as e:
            err = e
            if e.code != 429:
                break
        except Exception as e:  # network errors are reported, not hidden
            err = e
            break
    print(f"    failed {item['url'][:90]}: {err}", file=sys.stderr)
    return False


def targets():
    cat = json.loads((HERE / "catalog_spec.json").read_text())
    mat = json.loads((HERE / "experiments_matrix.json").read_text())
    for e in cat["entries"]:
        r = e["real_photo_references"]
        yield e["id"], r["wikimedia_commons"]["search_queries"], r.get("inaturalist"), r.get("gbif")
    for sid, s in mat["benchmark_subjects"].items():
        yield sid, s["real_photo_references"]["queries"]["wikimedia_commons"], None, None
    for lid, l in mat["lighting_stress_tests"].items():
        yield lid, l["real_photo_references"]["queries"]["wikimedia_commons"], None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="only these catalog, subject or lighting ids")
    ap.add_argument("--per-source", type=int, default=10, help="photos to keep per source per id")
    ap.add_argument("--dry-run", action="store_true", help="query and list, download nothing")
    a = ap.parse_args()

    man_path = REF / "catalog_manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    for tid, queries, inat, gb in targets():
        if a.ids and tid not in a.ids:
            continue
        found, seen = [], set()

        errors = []

        def take(label, gen):
            # one failing source or query must not lose the others
            try:
                for item in gen:
                    if item["url"] in seen:
                        continue
                    seen.add(item["url"])
                    if download(item, REF / tid, a.dry_run):
                        found.append(item)
                        time.sleep(0.3)
            except Exception as e:
                errors.append(f"{label}: {e}")
                print(f"  {tid}: {label}: {e}", file=sys.stderr)

        if inat:
            take("inaturalist", inaturalist(inat, a.per_source))
        if gb:
            take("gbif", gbif(gb, max(2, a.per_source // 2)))
        per_q = max(2, -(-a.per_source // max(1, len(queries))))
        for q in queries:
            take(f"commons '{q}'", commons_relaxed(q, per_q))
            time.sleep(1.5)
        manifest[tid] = {"photos": found, "errors": errors}
        by = {}
        for f in found:
            by[f["source"]] = by.get(f["source"], 0) + 1
        print(f"{tid}: {len(found)} photos {by}")
        if not a.dry_run:
            REF.mkdir(exist_ok=True)
            man_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
