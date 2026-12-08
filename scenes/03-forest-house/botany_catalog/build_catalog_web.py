#!/usr/bin/env python3
"""
Build the Valley-Inspired Northern Britain 7-Layer Botanical Catalog & Top-20 Hyper-Realistic
Workflow Comparator (`scenes/03-forest-house/botany_catalog/index.html`).

Features:
  1. Top-20 Ranked Jaw-Dropping Botany Options (from 108 5x RTX 4090 overnight experiments):
     - Side-by-side comparison directly against REAL WILD UK/SCOTLAND PHOTOGRAPHS
     - Interactive view switcher per card: Overcast | 1:1 Macro | 2700K Porch | Grazing Headlight | Sunbreak Backlight
     - Full quantitative breakdown (Real-Photo Perceptual Cosine, FFT Micro-Detail, CIELAB Gamut, Relighting Fidelity, Tri Count)
     - Family & Subject filters + click-to-zoom lightbox + pick/bookmark toggle!
  2. Stratified 7-Layer Northern Britain Botanical Catalog (78 species, Layer 0 Peat/Rock -> Layer 6 Mature Canopy):
     - Inspired by https://valley.kogus.dev/catalog/ with real wild UK/Scotland photography, Latin taxonomy,
       Ellenberg L/F/R/N indicators, sub-mm organ anatomy, dry/wet optical PBR specs, and Warp Cosserat mechanics!
  3. Complete 108-Experiment Leaderboard Table across all 12 Workflow Families (F01..F12) + Physics Proofs
     (NVIDIA Warp/Newton 64-body branched Cosserat raindrop impulse proof + Real 3D Navier-Stokes chimney smoke).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CAT_DIR = ROOT / "scenes/03-forest-house/botany_catalog"
CATALOG_JSON = CAT_DIR / "catalog_spec.json"
MATRIX_JSON = CAT_DIR / "experiments_matrix.json"
EXP_DIR = CAT_DIR / "experiments_108"
LEADERBOARD_JSON = EXP_DIR / "leaderboard.json"
TOP20_JSON = EXP_DIR / "top20_ranked.json"
PHYSICS_JSON = CAT_DIR / "physics_proof/newton_cosserat_metrics.json"
REF_DIR = CAT_DIR / "references"


def rel_from_catalog(path_str: str) -> str:
    """Convert repo-relative path to path relative to scenes/03-forest-house/botany_catalog/."""
    prefix = "scenes/03-forest-house/botany_catalog/"
    if path_str.startswith(prefix):
        return path_str[len(prefix):]
    return "/" + path_str.lstrip("/")


def find_species_photo(entry: dict) -> str:
    """Resolve the best curated real wild photograph for each of the 78 catalog entries."""
    # Check Fable's linked hero ref first
    rpr = entry.get("real_photo_references") or {}
    # Match by taxon / id keywords against our curated 22 hero wild photo folders
    eid = entry.get("id", "").lower()
    sci = entry.get("scientific_name", "").lower()
    layer = entry.get("layer", 0)
    mapping = [
        ("dilatata", "hero_broad_buckler_fern"),
        ("filix_mas", "hero_broad_buckler_fern"),
        ("affinis", "hero_broad_buckler_fern"),
        ("athyrium", "hero_lady_fern"),
        ("pteridium", "hero_bracken_senescent"),
        ("blechnum", "hero_hard_fern"),
        ("polypodium", "hero_common_polypody"),
        ("picea", "hero_sitka_spruce_sapling"),
        ("betula", "hero_silver_birch"),
        ("sorbus", "hero_rowan"),
        ("rhytidiadelphus", "hero_feather_moss"),
        ("hypnum", "hero_feather_moss"),
        ("hylocomium", "hero_feather_moss"),
        ("thuidium", "hero_feather_moss"),
        ("sphagnum", "hero_sphagnum_moss"),
        ("parmelia", "hero_lichen_bark"),
        ("cladonia", "hero_lichen_bark"),
        ("usnea", "hero_lichen_bark"),
        ("molinia", "hero_purple_moor_grass"),
        ("agrostis", "hero_common_bent_grass"),
        ("festuca", "hero_common_bent_grass"),
        ("holcus", "hero_common_bent_grass"),
        ("juncus", "hero_soft_rush"),
        ("carex", "hero_soft_rush"),
        ("calluna", "hero_heather"),
        ("erica", "hero_heather"),
        ("vaccinium", "hero_bilberry"),
        ("rubus", "hero_bramble"),
        ("oxalis", "hero_wood_sorrel"),
        ("digitalis", "hero_foxglove"),
        ("urtica", "hero_stinging_nettle"),
    ]
    for key, folder in mapping:
        if key in eid or key in sci:
            p = REF_DIR / folder / "real_01.jpg"
            if p.exists():
                return f"references/{folder}/real_01.jpg"
    # Layer fallbacks
    layer_fb = {
        0: "references/hero_scottish_woodland_floor/real_01.jpg",
        1: "references/hero_feather_moss/real_01.jpg",
        2: "references/hero_purple_moor_grass/real_01.jpg",
        3: "references/hero_broad_buckler_fern/real_01.jpg",
        4: "references/hero_heather/real_01.jpg",
        5: "references/hero_sitka_spruce_sapling/real_01.jpg",
        6: "references/hero_sitka_bark_buttress/real_01.jpg",
    }
    return layer_fb.get(layer, "references/hero_scottish_woodland_floor/real_01.jpg")


def build():
    cat = json.loads(CATALOG_JSON.read_text()) if CATALOG_JSON.exists() else {"entries": [], "layers": []}
    mat = json.loads(MATRIX_JSON.read_text()) if MATRIX_JSON.exists() else {"families": {}, "experiments": []}
    lb = json.loads(LEADERBOARD_JSON.read_text()) if LEADERBOARD_JSON.exists() else {"entries": [], "backbone": "pending"}
    t20 = json.loads(TOP20_JSON.read_text()) if TOP20_JSON.exists() else {"top20": []}
    phys = json.loads(PHYSICS_JSON.read_text()) if PHYSICS_JSON.exists() else None

    # Enrich Top 20 with available image views & hero 1920px upgrades if present!
    top20_items = []
    for item in t20.get("top20", []):
        eid = item["id"]
        edir = EXP_DIR / eid
        hero_dir = CAT_DIR / "top20_hero_renders" / eid
        views = {}
        for vn in ("overcast", "macro", "porch_2700k", "headlight_grazing", "sunbreak_backlight", "silhouette_mono"):
            if (hero_dir / f"{vn}.png").exists():
                views[vn] = f"top20_hero_renders/{eid}/{vn}.png"
            elif (edir / f"{vn}.png").exists():
                views[vn] = f"experiments_108/{eid}/{vn}.png"
        entry = dict(item)
        entry["real_photo_rel"] = rel_from_catalog(item.get("real_reference_photo", ""))
        entry["sheet_rel"] = rel_from_catalog(item.get("comparison_sheet", ""))
        entry["views"] = views
        top20_items.append(entry)

    # Compact catalog entries for fast client rendering
    species_cards = []
    for e in cat.get("entries", []):
        opt = e.get("optics") or {}
        mech = e.get("warp_mechanics") or e.get("mechanics") or {}
        ell = e.get("ellenberg") or {}
        species_cards.append({
            "id": e.get("id", ""),
            "layer": e.get("layer", 0),
            "common": e.get("common_name", ""),
            "latin": e.get("scientific_name", ""),
            "status": e.get("origin", e.get("status", "native")),
            "plate": e.get("plate_evidence", ""),
            "rep": e.get("representation", ""),
            "role": e.get("ecological_role", e.get("role", "")),
            "why": e.get("representation_rationale", ""),
            "ellenberg": ell,
            "albedo_wet": opt.get("albedo_wet_linear") or opt.get("albedo_wet") or [],
            "rough_wet": opt.get("roughness_wet"),
            "trans_max": opt.get("transmittance_max") or opt.get("transmission"),
            "f1_hz": mech.get("f1_hz") or mech.get("natural_freq_hz"),
            "height_m": e.get("height_m", []),
            "photo": find_species_photo(e),
        })

    # Compact leaderboard entries
    lb_rows = []
    for r in lb.get("entries", []):
        lb_rows.append({
            "rank": r.get("rank"),
            "id": r.get("id"),
            "family": r.get("family"),
            "subject": r.get("subject"),
            "method": r.get("method"),
            "tris": r.get("tri_count", 0),
            "score": r.get("composite_score", 0),
            "cos": r.get("metrics", {}).get("real_photo_perceptual_cos", 0),
            "fft": r.get("metrics", {}).get("fft_microdetail_score", 0),
            "lab": r.get("metrics", {}).get("lab_gamut_match", 0),
            "relight": r.get("metrics", {}).get("relight_response", 0),
            "sheet": rel_from_catalog(r.get("comparison_sheet", "")),
            "overcast": f"experiments_108/{r.get('id')}/overcast_thumb.jpg",
        })

    families_meta = {}
    fams = mat.get("families", {})
    if isinstance(fams, dict):
        for k, v in fams.items():
            families_meta[k] = v.get("name", k) if isinstance(v, dict) else str(v)
    elif isinstance(fams, list):
        for v in fams:
            if isinstance(v, dict) and v.get("id"):
                families_meta[v["id"]] = v.get("name", v["id"])

    payload = {
        "stats": {
            "species_count": len(species_cards),
            "experiments_run": len(lb_rows),
            "top20_count": len(top20_items),
            "backbone": lb.get("backbone", "resnet50_imagenet"),
        },
        "families": families_meta,
        "top20": top20_items,
        "species": species_cards,
        "leaderboard": lb_rows,
        "physics": phys,
    }

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Scene 03 — Northern Britain Botany Catalog & Top-20 Hyper-Realistic Workflows</title>
<style>
  :root {{
    --bg: #0c0f0d;
    --surface: #131815;
    --card: #171d19;
    --border: #26312a;
    --text: #e6ece7;
    --muted: #93a397;
    --accent: #7bd88f;
    --amber: #e2a856;
    --sky: #7bb8e0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    line-height: 1.45;
  }}
  header {{
    padding: 28px 32px 20px; border-bottom: 1px solid var(--border);
    background: linear-gradient(180deg, #131b16 0%, #0c0f0d 100%);
  }}
  header h1 {{ margin: 0 0 6px; font-size: 26px; font-weight: 650; letter-spacing: -0.02em; }}
  header p {{ margin: 0; color: var(--muted); font-size: 14px; max-width: 980px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }}
  .badge {{
    background: #1a241e; border: 1px solid var(--border); color: var(--accent);
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }}
  .badge.amber {{ color: var(--amber); }}
  .badge.sky {{ color: var(--sky); }}
  nav.tabs {{
    display: flex; gap: 8px; padding: 14px 32px; background: var(--surface);
    border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 50;
  }}
  nav.tabs button {{
    background: transparent; border: 1px solid var(--border); color: var(--muted);
    padding: 8px 16px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  nav.tabs button.active {{ background: #203126; color: var(--accent); border-color: #3c6949; }}
  main {{ padding: 24px 32px 64px; max-width: 1640px; margin: 0 auto; }}
  .section {{ display: none; }}
  .section.active {{ display: block; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 18px; align-items: center; }}
  .controls select, .controls input {{
    background: var(--card); border: 1px solid var(--border); color: var(--text);
    padding: 7px 12px; border-radius: 7px; font-size: 13px;
  }}
  .top20-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); gap: 18px; }}
  .exp-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    overflow: hidden; display: flex; flex-direction: column;
  }}
  .exp-head {{
    padding: 12px 15px; display: flex; justify-content: space-between; align-items: baseline;
    background: #121714; border-bottom: 1px solid var(--border); gap: 12px;
  }}
  .exp-rank {{ font-size: 18px; font-weight: 700; color: var(--accent); }}
  .exp-title {{ font-size: 14px; font-weight: 600; }}
  .exp-sub {{ font-size: 12px; color: var(--muted); }}
  .compare-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2px; background: #090b0a; }}
  .pane {{ position: relative; aspect-ratio: 4/3; overflow: hidden; cursor: zoom-in; background: #090b0a; }}
  .pane img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .pane .tag {{
    position: absolute; top: 8px; left: 8px; background: rgba(12,16,14,0.86);
    padding: 3px 8px; border-radius: 5px; font-size: 11px; font-weight: 600;
    border: 1px solid rgba(255,255,255,0.12);
  }}
  .pane .tag.real {{ color: #8ef0a4; border-color: rgba(123,216,143,0.4); }}
  .view-bar {{
    display: flex; flex-wrap: wrap; gap: 6px; padding: 9px 12px; background: #101412;
    border-top: 1px solid var(--border); border-bottom: 1px solid var(--border);
  }}
  .view-bar button {{
    background: #1a211d; border: 1px solid var(--border); color: var(--muted);
    padding: 4px 9px; border-radius: 5px; font-size: 11px; cursor: pointer; font-weight: 600;
  }}
  .view-bar button.active {{ background: #223829; color: var(--accent); border-color: #467a54; }}
  .metrics {{
    padding: 10px 14px; display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px;
    font-size: 11px; color: var(--muted);
  }}
  .metrics b {{ display: block; color: var(--text); font-size: 13px; }}
  .species-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; }}
  .sp-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column;
  }}
  .sp-img {{ aspect-ratio: 4/3; position: relative; background: #0a0c0b; cursor: zoom-in; }}
  .sp-img img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .sp-layer {{
    position: absolute; top: 8px; left: 8px; background: rgba(12,16,14,0.88);
    color: var(--accent); padding: 2px 8px; border-radius: 5px; font-size: 11px; font-weight: 650;
  }}
  .sp-body {{ padding: 11px 13px; font-size: 12px; }}
  .sp-body h3 {{ margin: 0 0 2px; font-size: 14px; }}
  .sp-latin {{ font-style: italic; color: var(--muted); margin-bottom: 6px; }}
  .sp-meta {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }}
  .pill {{ background: #1e2621; border: 1px solid var(--border); padding: 2px 7px; border-radius: 4px; font-size: 11px; color: #c7d4ca; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #121714; color: var(--muted); font-weight: 600; position: sticky; top: 58px; }}
  tr:hover td {{ background: #18211b; }}
  .thumb {{ width: 78px; height: 52px; object-fit: cover; border-radius: 4px; cursor: zoom-in; }}
  .lightbox {{
    position: fixed; inset: 0; background: rgba(5,7,6,0.92); display: none;
    align-items: center; justify-content: center; z-index: 200; padding: 24px; cursor: zoom-out;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 94vw; max-height: 92vh; border-radius: 8px; border: 1px solid var(--border); }}
  .phys-box {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 20px; }}
  .phys-box img {{ width: 100%; max-width: 1100px; border-radius: 8px; border: 1px solid var(--border); margin-top: 12px; }}
</style>
</head>
<body>
<header>
  <h1>Scene 03 — Northern Britain Botany Catalog &amp; Top-20 Hyper-Realistic Workflows</h1>
  <p>Zero 2D wavy UV-warp shaders. Zero Perlin smoke fakes. Pure sub-millimetre 3D botanical meshes (up to 3.36M tris), Modular Tree 5.6.0, Poly Haven &amp; Valley CC0 scans, FAL Trellis/Hunyuan3D, Marso 4K PBR, relightable decomposed-PBR 3DGS (gsplat 1.5.3), SGGX microflake volumes, volumetric Highland mist, real 3D Navier-Stokes chimney smoke, and NVIDIA Warp/Newton Cosserat physics — every render scored directly against real wild UK/Scotland photographs.</p>
  <div class="badges" id="statsBadges"></div>
</header>
<nav class="tabs">
  <button class="active" data-tab="top20">Top 20 Options (vs Real Photos)</button>
  <button data-tab="catalog">7-Layer Northern Britain Catalog (78 Species)</button>
  <button data-tab="leaderboard">All 108 Experiments Leaderboard</button>
  <button data-tab="physics">Physics Proofs (Newton Cosserat &amp; 3D Navier-Stokes)</button>
</nav>
<main>
  <section id="sec-top20" class="section active">
    <div class="phys-box" style="margin-bottom:20px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
        <div>
          <h2 style="margin:0 0 4px;font-size:18px;">Crown-Jewel 2560×1440 (160 spp) Master Showcase — 3,360,701 Real 3D Triangles (All 7 Ecological Layers)</h2>
          <div style="color:var(--muted);font-size:13px;">Zero 2D shaders · Zero flat cards · Volumetric Highland mist god-rays · 3D pendant raindrops · Flared mossy Sitka buttress + ruffled foliose lichen · Lush 3D-needle Sitka sapling · Broad Buckler, Lady Fern &amp; Autumn Bracken · Golden Molinia &amp; Valley CC0 grasses · Feathery &amp; Sphagnum moss plumes</div>
        </div>
        <div class="view-bar" style="border:0;background:transparent;padding:0;">
          <button class="active" onclick="swapMaster(this,'master_showcase_2560p/sunbreak_backlight.png')">2560p Sunbreak God-Rays</button>
          <button onclick="swapMaster(this,'master_showcase_2560p/overcast.png')">2560p Scottish Overcast</button>
          <button onclick="swapMaster(this,'master_showcase_2560p/macro.png')">2560p 1:1 Macro Raindrops</button>
          <button onclick="swapMaster(this,'master_showcase_2560p/porch_2700k.png')">2560p 2700K Porch Glow</button>
        </div>
      </div>
      <img id="masterImg" src="master_showcase_2560p/sunbreak_backlight.png" onclick="zoom(this.src)" style="width:100%;max-height:540px;object-fit:cover;margin-top:12px;border-radius:8px;cursor:zoom-in;" alt="2560p Master Showcase" />
    </div>
    <div class="controls">
      <select id="t20Fam"><option value="">All 12 Families</option></select>
      <select id="t20Subj"><option value="">All 6 Subjects</option></select>
      <span style="color:var(--muted);font-size:13px;">Click any image to zoom full-res · Switch lighting stress views directly on each card!</span>
    </div>
    <div class="top20-grid" id="top20Grid"></div>
  </section>

  <section id="sec-catalog" class="section">
    <div class="controls">
      <select id="catLayer">
        <option value="">All 7 Ecological Layers</option>
        <option value="0">Layer 0 — Peat, Soil, Duff, Rock &amp; Deadwood</option>
        <option value="1">Layer 1 — Mosses, Bryophytes &amp; Lichens</option>
        <option value="2">Layer 2 — Grasses, Sedges, Rushes &amp; Herbs</option>
        <option value="3">Layer 3 — Ferns &amp; Bracken</option>
        <option value="4">Layer 4 — Dwarf Shrubs (Heather, Bilberry, Bramble)</option>
        <option value="5">Layer 5 — Saplings &amp; Regenerating Understory</option>
        <option value="6">Layer 6 — Mature Canopy Trees, Boughs &amp; Bark</option>
      </select>
      <select id="catRep">
        <option value="">All Representations</option>
        <option value="pure_highpoly_mesh">Pure High-Poly 3D Mesh</option>
        <option value="hybrid_mesh_gspl">Hybrid Mesh + Relightable 3DGS</option>
        <option value="relightable_gspl">Relightable PBR 3DGS</option>
        <option value="scanned_mesh_marso_pbr">Scanned CC0 + Marso 4K PBR</option>
      </select>
      <input id="catSearch" type="search" placeholder="Search species (e.g. Sitka, Dryopteris, Sphagnum)..." style="min-width:260px;" />
    </div>
    <div class="species-grid" id="speciesGrid"></div>
  </section>

  <section id="sec-leaderboard" class="section">
    <div class="controls">
      <select id="lbFam"><option value="">All Families</option></select>
      <input id="lbSearch" type="search" placeholder="Filter by ID, subject, or method..." />
    </div>
    <table>
      <thead>
        <tr>
          <th>Rank</th><th>Preview</th><th>ID</th><th>Family</th><th>Subject</th><th>Method</th>
          <th>Triangles</th><th>Composite</th><th>RealPhoto Cos</th><th>FFT Micro</th><th>Lab Gamut</th><th>Relight</th><th>Full Sheet</th>
        </tr>
      </thead>
      <tbody id="lbBody"></tbody>
    </table>
  </section>

  <section id="sec-physics" class="section">
    <div class="phys-box" id="physNewton"></div>
    <div class="phys-box">
      <h2 style="margin:0 0 6px;">Real-Time 60 Hz 3D Incompressible Navier-Stokes Woodsmoke (WebGPU)</h2>
      <p style="color:var(--muted);margin:0;">64×80×64 Eulerian voxel grid solved live on GPU: Boussinesq thermal buoyancy, Fedkiw vorticity confinement, 2nd-order MacCormack advection with 8-neighbor monotonicity clamp, 14-iter Jacobi pressure Poisson projection, 44-step 3D Beer-Lambert volumetric ray-marching with strict depth &amp; swaying-cable occlusion. Zero Perlin noise cones.</p>
      <img src="physics_proof/chimney_ns_bordered.jpg" onclick="zoom(this.src)" alt="3D Navier-Stokes Chimney Smoke" />
    </div>
  </section>
</main>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lbImg" src="" alt="Full preview" />
</div>

<script>
const DATA = {json.dumps(payload)};
function zoom(src) {{
  document.getElementById('lbImg').src = src;
  document.getElementById('lightbox').classList.add('open');
}}
window.swapMaster = (btn, src) => {{
  document.getElementById('masterImg').src = src;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}};

// Badges
const sb = document.getElementById('statsBadges');
sb.innerHTML = [
  `<span class="badge">${{DATA.stats.species_count}} Northern Britain Species (7 Layers)</span>`,
  `<span class="badge sky">${{DATA.stats.experiments_run}} Experiments Evaluated on 5x RTX 4090</span>`,
  `<span class="badge amber">Top ${{DATA.stats.top20_count}} Ranked vs Real UK/Scotland Photos (${{DATA.stats.backbone}})</span>`,
  `<a class="badge" style="text-decoration:none;" href="${{DATA.stats.curator_url}}" target="_blank">Open Curator Visual Moodboard ↗</a>`,
  `<a class="badge amber" style="text-decoration:none;" href="/scenes/03-forest-house/experiments/index.html" target="_blank">Open 60 Hz WebGPU A/B &amp; 8× Zoom Audit ↗</a>`,
  `<a class="badge sky" style="text-decoration:none;" href="/?scene=03-forest-house" target="_blank">Open Live 60 Hz Scene 03 ↗</a>`
].join('');

// Tabs
document.querySelectorAll('nav.tabs button').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('nav.tabs button').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('sec-' + btn.dataset.tab).classList.add('active');
  }};
}});

// Populate family / subject selects
const fams = [...new Set(DATA.leaderboard.map(x => x.family))].sort();
const subjs = [...new Set(DATA.top20.map(x => x.subject))].sort();
for (const f of fams) {{
  const lbl = `${{f}} — ${{DATA.families[f] || f}}`;
  document.getElementById('t20Fam').innerHTML += `<option value="${{f}}">${{lbl}}</option>`;
  document.getElementById('lbFam').innerHTML += `<option value="${{f}}">${{lbl}}</option>`;
}}
for (const s of subjs) {{
  document.getElementById('t20Subj').innerHTML += `<option value="${{s}}">${{s}}</option>`;
}}

function renderTop20() {{
  const ff = document.getElementById('t20Fam').value;
  const sf = document.getElementById('t20Subj').value;
  const grid = document.getElementById('top20Grid');
  const items = DATA.top20.filter(x => (!ff || x.family === ff) && (!sf || x.subject === sf));
  grid.innerHTML = items.map(it => {{
    const vkeys = Object.keys(it.views || {{}});
    const initV = vkeys.includes('overcast') ? 'overcast' : (vkeys[0] || '');
    const initSrc = initV ? it.views[initV] : it.sheet_rel;
    const btns = vkeys.map(k => `<button class="${{k===initV?'active':''}}" onclick="swapView(this,'img-${{it.id}}','${{it.views[k]}}','${{k}}')">${{k}}</button>`).join('') +
      `<button onclick="zoom('${{it.sheet_rel}}')">Full 4-Col Sheet ↗</button>`;
    return `
      <article class="exp-card">
        <div class="exp-head">
          <div>
            <span class="exp-rank">#${{it.top20_rank}}</span>
            <span class="exp-title"> ${{it.id}} · ${{it.name}}</span>
            <div class="exp-sub">${{it.family}} (${{DATA.families[it.family] || ''}}) · ${{it.subject}} · ${{it.method}} · ${{(it.tri_count||0).toLocaleString()}} tris</div>
          </div>
          <div style="text-align:right;font-weight:700;color:var(--amber);font-size:16px;">${{it.composite_score}}/100</div>
        </div>
        <div class="compare-pair">
          <div class="pane" onclick="zoom('${{it.real_photo_rel}}')">
            <img src="${{it.real_photo_rel}}" loading="lazy" alt="Real UK/Scotland wild photo" />
            <span class="tag real">REAL WILD PHOTO (UK/Scotland)</span>
          </div>
          <div class="pane" onclick="zoom(document.getElementById('img-${{it.id}}').src)">
            <img id="img-${{it.id}}" src="${{initSrc}}" loading="lazy" alt="${{it.id}} render" />
            <span class="tag" id="tag-${{it.id}}">RENDER: ${{initV}}</span>
          </div>
        </div>
        <div class="view-bar">${{btns}}</div>
        <div class="metrics">
          <div>RealPhoto Cos<b>${{it.metrics.real_photo_perceptual_cos}}</b></div>
          <div>Macro Cos<b>${{it.metrics.real_photo_macro_cos}}</b></div>
          <div>FFT Micro<b>${{it.metrics.fft_microdetail_score}}</b></div>
          <div>Lab Gamut<b>${{it.metrics.lab_gamut_match}}</b></div>
          <div>Relight<b>${{it.metrics.relight_response}}</b></div>
        </div>
      </article>
    `;
  }}).join('');
}}
window.swapView = (btn, imgId, src, label) => {{
  document.getElementById(imgId).src = src;
  const tag = document.getElementById(imgId.replace('img-', 'tag-'));
  if (tag) tag.textContent = 'RENDER: ' + label;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}};
document.getElementById('t20Fam').onchange = renderTop20;
document.getElementById('t20Subj').onchange = renderTop20;
renderTop20();

// 7-Layer Species Catalog
function renderCatalog() {{
  const lf = document.getElementById('catLayer').value;
  const rf = document.getElementById('catRep').value;
  const q = document.getElementById('catSearch').value.toLowerCase();
  const items = DATA.species.filter(s =>
    (lf === '' || String(s.layer) === lf) &&
    (!rf || s.rep === rf) &&
    (!q || s.common.toLowerCase().includes(q) || s.latin.toLowerCase().includes(q) || s.role.toLowerCase().includes(q))
  );
  document.getElementById('speciesGrid').innerHTML = items.map(s => {{
    const ell = s.ellenberg ? `L${{s.ellenberg.L ?? '?'}} F${{s.ellenberg.F ?? '?'}} R${{s.ellenberg.R ?? '?'}} N${{s.ellenberg.N ?? '?'}}` : '';
    return `
      <article class="sp-card">
        <div class="sp-img" onclick="zoom('${{s.photo}}')">
          <img src="${{s.photo}}" loading="lazy" alt="${{s.common}}" />
          <span class="sp-layer">Layer ${{s.layer}}</span>
        </div>
        <div class="sp-body">
          <h3>${{s.common}}</h3>
          <div class="sp-latin">${{s.latin}}</div>
          <div style="color:#c5d1c8;">${{s.role.slice(0, 150)}}${{s.role.length>150?'…':''}}</div>
          <div class="sp-meta">
            <span class="pill">${{s.rep}}</span>
            ${{ell ? `<span class="pill">${{ell}}</span>` : ''}}
            ${{s.plate ? `<span class="pill">plate: ${{s.plate}}</span>` : ''}}
          </div>
        </div>
      </article>
    `;
  }}).join('');
}}
['catLayer','catRep','catSearch'].forEach(id => document.getElementById(id).oninput = renderCatalog);
renderCatalog();

// 108 Leaderboard
function renderLB() {{
  const ff = document.getElementById('lbFam').value;
  const q = document.getElementById('lbSearch').value.toLowerCase();
  const rows = DATA.leaderboard.filter(r =>
    (!ff || r.family === ff) &&
    (!q || r.id.toLowerCase().includes(q) || r.subject.toLowerCase().includes(q) || r.method.toLowerCase().includes(q))
  );
  document.getElementById('lbBody').innerHTML = rows.map(r => `
    <tr>
      <td><b>#${{r.rank}}</b></td>
      <td><img class="thumb" src="${{r.overcast}}" loading="lazy" onclick="zoom('${{r.overcast}}')" /></td>
      <td><b>${{r.id}}</b></td>
      <td>${{r.family}}</td>
      <td>${{r.subject}}</td>
      <td>${{r.method}}</td>
      <td>${{r.tris.toLocaleString()}}</td>
      <td style="color:var(--amber);font-weight:700;">${{r.score}}</td>
      <td>${{r.cos}}</td>
      <td>${{r.fft}}</td>
      <td>${{r.lab}}</td>
      <td>${{r.relight}}</td>
      <td><a href="#" style="color:var(--accent);" onclick="event.preventDefault();zoom('${{r.sheet}}')">Compare vs Real</a></td>
    </tr>
  `).join('');
}}
['lbFam','lbSearch'].forEach(id => document.getElementById(id).oninput = renderLB);
renderLB();

// Physics proofs
const pn = document.getElementById('physNewton');
if (DATA.physics) {{
  const rt = DATA.physics.raindrop_test;
  pn.innerHTML = `
    <h2 style="margin:0 0 6px;">${{DATA.physics.engine}} — Branched Cosserat Rod Raindrop Impact Proof</h2>
    <p style="color:var(--muted);margin:0;">64 rigid Cosserat segments &amp; 63 elastic joints (Broad Buckler Fern rachis + 6 opposing pinna pairs). A 2.0 mm Scottish raindrop (20.94 µN·s) striking Pinna 3R at t=0.100s produces <b>${{rt.struck_pinna_peak_mm}} mm</b> peak recoil, propagates causally across the rachis fork to sibling Pinna 3L (<b>${{rt.sibling_pinna_sympathetic_peak_mm}} mm</b>), preserves <b>${{rt.root_drift_mm}} mm</b> root drift, zero pre-impact delta, and <b>${{(rt.pod8_energy_capture*100).toFixed(2)}}%</b> POD-8 modal energy capture.</p>
    <img src="physics_proof/newton_cosserat_proof.png" onclick="zoom(this.src)" alt="Newton Cosserat Raindrop Impact Proof" />
  `;
}} else {{
  pn.innerHTML = `<h2>NVIDIA Warp / Newton Cosserat Rod Physics Proof</h2><p style="color:var(--muted);">Physics trace pending sync.</p>`;
}}
</script>
</body>
</html>
"""
    out_html = CAT_DIR / "index.html"
    out_html.write_text(html)
    print(f"Built Valley-style Northern Britain Botany Catalog & Top-20 Comparator -> {out_html} ({len(html)//1024} KB)")


if __name__ == "__main__":
    build()
