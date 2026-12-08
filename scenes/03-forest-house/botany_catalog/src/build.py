"""Build catalog_spec.json and experiments_matrix.json for Scene 03.

    python3 scenes/03-forest-house/botany_catalog/src/build.py

Both JSON files are generated; edit the data modules beside this file, not the JSON.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import layer0, layer1, layer2, layer3, layer4, layer5, layer6  # noqa: E402,F401
import refs  # noqa: E402
import experiments as X  # noqa: E402

OUT = HERE.parent

BRIEF_SPECIES = [
    "Sphagnum capillifolium", "Sphagnum palustre", "Rhytidiadelphus loreus", "Hylocomium splendens",
    "Polytrichum commune", "Racomitrium aciculare", "Hypnum cupressiforme", "Usnea subfloridana", "Parmelia saxatilis",
    "Agrostis capillaris", "Molinia caerulea", "Deschampsia flexuosa", "Juncus effusus", "Carex binervis",
    "Oxalis acetosella", "Digitalis purpurea", "Urtica dioica",
    "Dryopteris dilatata", "Dryopteris filix-mas", "Athyrium filix-femina", "Blechnum spicant", "Pteridium aquilinum",
    "Polypodium vulgare",
    "Vaccinium myrtillus", "Calluna vulgaris", "Erica cinerea", "Rubus fruticosus", "Ulex europaeus",
    "Picea sitchensis", "Betula pubescens", "Sorbus aucuparia", "Salix caprea",
    "Pinus sylvestris", "Betula pendula", "Alnus glutinosa",
]
REQUIRED_KEYS = ["id", "layer", "common_name", "latin_name", "height_range_m", "ellenberg", "micro_habitat_in_scene03",
                 "anatomical_spec", "optical_pbr_spec", "physics_spec", "recommended_representation", "studio_prompt",
                 "real_photo_references"]

CONVENTIONS = {
    "site": "Scene 03, a forestry cottage in a Sitka spruce and birch glen, south-west Scotland or the southern Highland edge. "
            "Wet, acid, oceanic upland: rain most days, peaty gley soils, pH 3.5-5 except on mortar and midden.",
    "micro_habitats": {
        "sitka_stand_left": "closed 35-50 year Sitka, floor light under 5% of open sky, needle duff, almost no vascular plants",
        "stand_edge": "the lit margin of the stand and the four foreground trunks: mosses, wood-sorrel, buckler-fern, bilberry",
        "foreground_bank": "raised, peaty, bracken-dominated bank with big ferns, moss cushions, boulders and the Sitka sapling",
        "wet_hollow": "rushy, Molinia and Sphagnum ground between the bank and the cottage",
        "forestry_track": "back-left track with water-filled ruts, stony crown, ditch and cutting",
        "cottage_and_workshop": "granite rubble walls with lime mortar, slate roof, mossy corrugated tin roof, wood pile, enriched ground",
        "birch_edge_right": "silver and downy birch in front of spruce on the right, with a snag",
        "misty_valley": "far conifer walls, larch belt, alder along the burn, hill ridge in cloud",
    },
    "season": {
        "brief": "early autumn",
        "what_the_plate_shows": "Later than early autumn: bracken is fully russet and collapsed and the birch crowns are almost bare, which in this district means late October to November.",
        "how_the_catalog_handles_it": "Every seasonal entry gives two values: dead_senescent_ratio for early autumn as briefed, and dead_senescent_ratio_plate_match for the state the locked plate shows. Anything that must sit in the plate at rest should use the plate value.",
        "open_question": "Which season wins where they disagree is the user's decision; the plate is locked, so the catalog defaults renders to the plate value.",
    },
    "corrections_to_the_brief": [
        "'Endemic': none of these species is endemic to northern Britain. All are native here except Sitka spruce and hybrid larch, which are introduced plantation trees. Each entry carries status_in_northern_britain.",
        "'Dalradian granite': the Dalradian is a group of metamorphic rocks (schist, slate, quartzite), not granite. The granites of this region are later Caledonian intrusions. The entry is named 'granite walling stone' and described as granite built on schist country rock.",
        "'Cuticle clearcoat IOR 1.333': 1.333 is the index of the water film on a wet leaf, and is stored as clearcoat_ior_wet_film. A dry leaf cuticle is nearer 1.45.",
        "Valley catalog: its page states no licence, and its 28 species are lowland meadow plants. Only Agrostis capillaris, Holcus lanatus and Rumex acetosa overlap this catalog; a few more suit the cottage's old grass. See experiments family F03.",
        "'EGSR-2026 ageing/wetness spectral BSDF': I could not identify the specific paper meant, so family F09 is specified from first principles (pigment-based leaf optics, porous darkening, water film) and names no paper.",
    ],
    "ellenberg": {
        "scales": {"L": "light 1-9", "F": "moisture 1-12", "R": "reaction (pH) 1-9", "N": "nitrogen/fertility 1-9"},
        "provenance": "British recalibrations: PLANTATT for vascular plants, BRYOATT for bryophytes, Wirth for lichens. Values were written from memory, not read from the tables, and each carries a confidence. Check any marked medium or low against the tables before publishing them as fact.",
        "layer_0": "For substrates the four numbers describe the micro-site, so they can be matched against species values.",
        "scatter_rule": "Place a species where the micro-site's L and F are within 2 units of the species' values; density falls off as a gaussian with sigma 1.2 units. R and N gate the special cases: nettle, ivy, goat willow and bramble only where N is 6 or more; maidenhair spleenwort only on mortar.",
    },
    "anatomy": {
        "units": "millimetres unless the key says otherwise; ranges are [min, max]",
        "min_feature_mm": "the smallest feature that should be real geometry or a single splat within the macro audit distance",
        "provenance": "Dimensions are standard flora values written from memory. They are correct to the precision a flora gives, not measurements from this site.",
    },
    "optics": {
        "colour_space": "linear Rec.709, scene-referred albedo",
        "wet_film": "water, index 1.333; clearcoat_weight_wet is film coverage at full wetness",
        "roughness": "front = upper or outer face, back = lower or inner face",
        "sss": "sss_thickness_mm is the organ's optical thickness; sss_transmission_tint_linear is the colour of light after one pass through it",
        "provenance": "Albedo and roughness values are starting points chosen to be physically plausible (green leaves about 10% green reflectance, wet porous materials about half their dry value). They are not measured. Family F09 and the real-photo colour statistics exist to correct them.",
    },
    "physics": {
        "frequency_formula": "f1 = C / (2 pi) * sqrt(E * d^2 / (16 * rho)) / L^2 / sqrt(1 + foliage_load_ratio); C runs from 3.516 (uniform rod) to 8.72 (full cone) with taper; wet value divides by sqrt(1 + wet_mass_fraction)",
        "tree_formula": "f = 0.0766 + 3.1219 * DBH[cm] / H[m]^2, a conifer sway regression recalled from Moore and Maguire (2004); check the coefficients before quoting",
        "raindrop": {"diameter_mm": 2.5, "mass_mg": 8.2, "fall_speed_m_s": 7.4, "impulse_N_s": 6.05e-05,
                     "source": "bundle/botany_modes.json calibration values"},
        "provenance": "Frequencies are computed by build.py from the inputs shown, not typed in. Stiffness, damping and retention inputs are plausible priors, not measurements.",
        "disagreement_with_existing_sim": "bundle/botany_modes.json gives 0.25 Hz for the lady-fern frond, 5.5 Hz for the sapling branch and 1.0 Hz for the overhanging bough. This catalog's analytic values for the comparable rods are listed beside them as warp_v1_f1_hz. They differ by up to about four times; experiment F12-09 is there to settle it against footage.",
    },
    "representation_enum": list(common.REPRESENTATIONS),
    "frame_budget_proposed": {"total_ms_at_4k": 16.6, "botany_share_ms": 8.0, "triangles": 6000000, "splats": 2500000,
                              "note": "Proposed here; the repo states no budget for Scene 03 botany. The foliage probe ran at over 60 fps at 1280x720 with 32,628 triangles and 62,724 splats."},
    "hard_rules": ["No 2D UV-warp sway: plants move only as 3D geometry or splats on simulated bones.",
                   "No noise-shaped cones or volumes standing in for a plant, tree, smoke or light.",
                   "Every species placed must be in this catalog and placed by the scatter rule."],
    "real_photo_references": {
        "what": "Every entry carries the queries and checkpoints needed to download real photographs and judge renders against them.",
        "download_with": "python3 scenes/03-forest-house/botany_catalog/fetch_references.py",
        "region_box": refs.BBOX, "months_for_seasonal_species": refs.MONTHS,
    },
    "valley_catalog_crosswalk": {
        "source": "https://valley.kogus.dev/catalog/ (28 species, 2 individuals each, GLB)",
        "in_this_catalog": {"l2_agrostis_capillaris": "bent", "l2_holcus_lanatus": "yorkshire-fog", "l2_rumex_acetosa": "sorrel"},
        "also_suitable_on_the_cottage_grass": ["vernal", "red-fescue", "buttercup", "white-clover", "ribwort", "selfheal", "yarrow"],
        "licence": "not stated on the page; confirm before use",
    },
}


def main():
    entries = common.ENTRIES
    for e in entries:
        e["real_photo_references"] = refs.build(e)

    # ---- validation
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids)), [k for k, v in Counter(ids).items() if v > 1]
    assert set(ids) == set(refs.REFS), (set(ids) ^ set(refs.REFS))
    assert len(entries) >= 36
    per_layer = Counter(e["layer"] for e in entries)
    assert set(per_layer) == set(range(7)), per_layer
    latin_all = " | ".join(e["latin_name"] for e in entries)
    missing = [s for s in BRIEF_SPECIES if s not in latin_all]
    assert not missing, missing
    for e in entries:
        for k in REQUIRED_KEYS:
            assert k in e and e[k] not in (None, "", [], {}), (e["id"], k)
        assert e["optical_pbr_spec"]["clearcoat_ior_wet_film"] == 1.333
        assert "E_GPa" in e["physics_spec"] and "raindrop_retention_mg" in e["physics_spec"]
        assert all(1 <= e["ellenberg"][k] <= 12 for k in "LFRN"), e["id"]
        assert e["height_range_m"][0] <= e["height_range_m"][1], e["id"]
        if e["layer"] > 0 and "dead_senescent_ratio" not in e["anatomical_spec"]:
            raise AssertionError(("no senescent ratio", e["id"]))
        r = e["real_photo_references"]
        assert len(r["anatomy_checkpoints_macro"]) >= 2 and len(r["anatomy_checkpoints_field_wet_overcast"]) >= 2, e["id"]

    families, exps = X.build()
    assert len(families) == 12 and len(exps) == 108
    eids = [x["id"] for x in exps]
    assert len(set(eids)) == 108
    assert len({x["name"] for x in exps}) == 108, "experiment names must be distinct"
    idset = set(ids)
    for x in exps:
        if x["species"] != "all":
            bad = [s for s in x["species"] if s not in idset]
            assert not bad, (x["id"], bad)
        assert x["representation"] in common.REPRESENTATIONS
    for sid, s in X.SUBJECTS.items():
        if isinstance(s["species"], list):
            bad = [k for k in s["species"] if k not in idset]
            assert not bad, (sid, bad)
            s["real_photo_references"] = {
                "download_dir": f"references/{sid}/",
                "queries": s.pop("real_photo_queries"),
                "also_use_species_sets": [f"references/{k}/" for k in s["species"]],
                "checkpoints": s["pass_checkpoints"],
            }
        else:
            s["real_photo_references"] = {"download_dir": f"references/{sid}/", "queries": s.pop("real_photo_queries"),
                                          "also_use_species_sets": "every species placed", "checkpoints": s["pass_checkpoints"]}
    for lid, l in X.LIGHTING.items():
        l["real_photo_references"] = {"download_dir": f"references/{lid}/",
                                      "queries": {"wikimedia_commons": l.pop("real_photo_queries")},
                                      "ground_truth": l.pop("has_real_ground_truth")}

    total = sum(x["est_gpu_min"]["total"] for x in exps) + X.EXECUTION["shared_teacher_reference"]["gpu_min"]
    budget = X.EXECUTION["night_budget_gpu_min"]
    usable = budget * (1 - X.EXECUTION["reserve_fraction"])
    run_last = ["F04-02", "F04-06", "F05-03", "F05-04", "F05-06", "F03-08", "F03-09", "F02-07", "F07-06",
                "F10-08", "F10-09", "F11-09", "F08-07", "F12-06", "F09-08"]
    freed = sum(x["est_gpu_min"]["total"] for x in exps if x["id"] in run_last)
    X.EXECUTION["budget_check"] = {
        "estimated_gpu_min_all_108": total,
        "night_budget_gpu_min": budget,
        "usable_after_reserve_gpu_min": round(usable),
        "fits_whole_budget": total <= budget,
        "fits_with_reserve": total <= usable,
        "run_last": run_last,
        "gpu_min_freed_if_run_last_are_skipped": freed,
        "fits_with_reserve_if_run_last_skipped": total - freed <= usable,
        "note": "Minutes are my estimates, not measurements. The run_last list is the lowest-information experiments (expected failures and narrow ablations); they run only if the night is ahead of schedule.",
    }
    n_api = sum(1 for x in exps if x["needs_spend_approval"])

    catalog = {
        "schema": "infinite-scenes/botany-catalog/1",
        "scene": "03-forest-house",
        "generated_by": "scenes/03-forest-house/botany_catalog/src/build.py",
        "summary": {"entries": len(entries), "per_layer": {str(k): per_layer[k] for k in sorted(per_layer)},
                    "listed_in_brief": sum(1 for e in entries if e["listed_in_brief"]),
                    "added": sum(1 for e in entries if not e["listed_in_brief"]),
                    "by_representation": dict(Counter(e["recommended_representation"] for e in entries)),
                    "by_plate_evidence": dict(Counter(e["plate_evidence"] for e in entries))},
        "layers": {str(k): v for k, v in common.LAYERS.items()},
        "conventions": CONVENTIONS,
        "entries": sorted(entries, key=lambda e: (e["layer"], not e["listed_in_brief"])),
    }
    matrix = {
        "schema": "infinite-scenes/botany-experiments/1",
        "scene": "03-forest-house",
        "generated_by": "scenes/03-forest-house/botany_catalog/src/build.py",
        "catalog": "scenes/03-forest-house/botany_catalog/catalog_spec.json",
        "summary": {"families": len(families), "experiments": len(exps),
                    "per_subject": dict(Counter(x["subject"] for x in exps)),
                    "per_representation": dict(Counter(x["representation"] for x in exps)),
                    "need_spend_approval": n_api,
                    "runs_per_experiment": "4 lighting tests x (path-traced reference + live render + 12 s clip)"},
        "status": "Design only. Nothing in this file has been run; no render or score exists yet.",
        "hard_rule_lint": X.HARD_RULE_LINT,
        "benchmark_subjects": X.SUBJECTS,
        "lighting_stress_tests": X.LIGHTING,
        "tools": X.TOOLS,
        "common_tail": X.COMMON_TAIL,
        "metrics": X.METRICS,
        "real_photo_harness": X.REAL_PHOTO_HARNESS,
        "execution": X.EXECUTION,
        "families": families,
        "experiments": exps,
    }
    (OUT / "catalog_spec.json").write_text(json.dumps(catalog, indent=1, ensure_ascii=False) + "\n")
    (OUT / "experiments_matrix.json").write_text(json.dumps(matrix, indent=1, ensure_ascii=False) + "\n")

    print("catalog entries:", len(entries), dict(sorted(per_layer.items())))
    print("brief species covered:", len(BRIEF_SPECIES), "missing:", missing)
    print("experiments:", len(exps), "families:", len(families), "spend-gated:", n_api)
    print("per subject:", dict(Counter(x["subject"] for x in exps)))
    print("gpu-min estimate:", total, "of", budget, "| usable with reserve:", round(usable),
          "| after skipping run_last:", total - freed)


if __name__ == "__main__":
    main()
