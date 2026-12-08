"""Layer 1: bryophytes, lichens and biofilms."""
from common import E, O, R, RIGID

MOSS_WHY = ("Leaves are 1-4 mm and overlap by the thousand: sub-pixel from the locked camera. Decomposed-PBR splats, "
            "one per leaf or per shoot tip, with real instanced shoots only inside the macro audit distance.")

E("l1_sphagnum_capillifolium", 1, "Red bog-moss", "Sphagnum capillifolium", "native",
  (0.03, 0.20), (7, 7, 2, 1),
  "Tight crimson-and-green hummocks on the wettest peat of the foreground bank and at the foot of the bank where "
  "seepage reaches the surface; the red-tinged cushions at lower centre of frame.",
  {"capitulum_diameter_mm": [8, 15], "capitulum_shape": "dense hemispherical pom-pom, flat-topped in hummocks",
   "stem_diameter_mm": [0.4, 0.7], "shoot_density_per_cm2": [3, 6],
   "fascicle": "3-4 branches per fascicle, 2 spreading 8-15 mm and 1-2 pendent lying along the stem",
   "branch_leaf_length_mm": [0.9, 1.4], "branch_leaf_shape": "ovate-lanceolate, concave, tip inrolled",
   "stem_leaf_length_mm": [1.0, 1.5], "phyllotaxis": "5-ranked on branches",
   "hummock_height_mm": [80, 300], "min_feature_mm": 0.1},
  O([0.30, 0.13, 0.11], [0.16, 0.035, 0.035], 0.85, 0.85, 0.35, 0.6, [0.45, 0.10, 0.08],
    moss_tip_wetness=0.9, hydration_colour_shift="whitens and loses red as hyaline cells empty; full colour only when saturated",
    note="Wet capitula hold bead-sized water lenses between branches; these give pinpoint speculars, not a sheet."),
  R(0.05, 0.6, 0.6, 0.06, 6.0, 0.6, 350, "per capitulum (16-25 times dry mass held in hyaline cells)", wet=3.0, organ="shoot",
    note="Shoots support each other in the cushion; treat the hummock as a soft body, k about 2 kPa, that dimples under drops."),
  "relightable_gspl", MOSS_WHY,
  "Macro of a saturated hummock of red bog-moss Sphagnum capillifolium: tightly packed crimson and green pom-pom heads "
  "8-15 mm across seen from above, water held between the branches.",
  plate="visible", conf="medium", early=0.05)

E("l1_sphagnum_palustre", 1, "Blunt-leaved bog-moss", "Sphagnum palustre", "native",
  (0.05, 0.25), (6, 8, 3, 2),
  "Loose pale-green carpets in the rushy hollow below the bank, in the ditch along the track and under the Sitka edge "
  "where drainage water collects.",
  {"capitulum_diameter_mm": [15, 25], "capitulum_shape": "large, loose, star-like with fat tapering branches",
   "stem_diameter_mm": [0.8, 1.2], "shoot_density_per_cm2": [0.8, 2],
   "fascicle": "4-5 branches, 2-3 spreading 15-25 mm, swollen (tumid) 2-3 mm thick",
   "branch_leaf_length_mm": [1.8, 2.5], "branch_leaf_shape": "broadly ovate, deeply concave, hooded (cucullate) tip",
   "shoot_length_mm": [80, 250], "min_feature_mm": 0.2},
  O([0.38, 0.38, 0.24], [0.17, 0.20, 0.07], 0.82, 0.82, 0.40, 1.0, [0.40, 0.48, 0.15],
    moss_tip_wetness=0.95, hydration_colour_shift="pale ochre-green wet, almost white when dry"),
  R(0.04, 1.0, 1.0, 0.10, 8.0, 0.6, 900, "per capitulum", wet=3.5, organ="shoot",
    note="Carpet behaves as a waterlogged sponge; a footprint stays for hours."),
  "relightable_gspl", MOSS_WHY,
  "Macro of a wet carpet of blunt-leaved bog-moss Sphagnum palustre: large pale green and ochre star-shaped heads 2 cm "
  "across with fat swollen branches, glistening.",
  plate="probable", conf="medium", early=0.05)

E("l1_rhytidiadelphus_loreus", 1, "Little shaggy-moss", "Rhytidiadelphus loreus", "native",
  (0.03, 0.15), (5, 6, 2, 2),
  "Deep shaggy wefts over the duff and boulders along the lit edge of the Sitka stand and across the mossy lower-left "
  "foreground; the commonest big moss on this bank.",
  {"shoot_length_mm": [80, 200], "stem": "red-brown, 0.5-0.8 mm, visible through wet leaves",
   "branching": "irregularly pinnate, branches 5-20 mm at 50-70 degrees, tips curved down",
   "leaf_length_mm": [3, 4], "leaf_shape": "long-tapering from a pleated base, curved to one side (falcate-secund)",
   "leaf_insertion": "spreading 45-90 degrees giving the shaggy look", "weft_depth_mm": [40, 120],
   "min_feature_mm": 0.15},
  O([0.20, 0.24, 0.07], [0.12, 0.17, 0.035], 0.60, 0.70, 0.45, 0.4, [0.35, 0.45, 0.08],
    moss_tip_wetness=0.7, note="Glossy leaves: this moss glitters wet, with yellow-green tips over darker green depths."),
  R(0.3, 0.65, 0.4, 0.10, 4.0, 0.35, 30, "per shoot tip (20 mm)", wet=1.5, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of little shaggy-moss Rhytidiadelphus loreus on a spruce forest floor: long yellow-green shoots with red stems "
  "and curved, swept-back pointed leaves, loosely branched, wet.",
  plate="probable", conf="medium", early=0.1)

E("l1_hylocomium_splendens", 1, "Glittering wood-moss", "Hylocomium splendens", "native",
  (0.03, 0.15), (6, 5, 3, 2),
  "On the drier crest of the bank among bilberry and heather and on the lit side of boulders; mixes with Pleurozium.",
  {"shoot_length_mm": [100, 200], "growth_form": "stair-step: a new arching frond rises from the middle of last year's, 3-6 steps",
   "step_length_mm": [20, 35], "frond_shape": "flat, triangular, 2-3 times pinnate, 15-30 mm wide",
   "stem": "red, 0.5-0.7 mm, clothed in branched green paraphyllia",
   "stem_leaf_length_mm": [2, 3], "branch_leaf_length_mm": [0.6, 1.2],
   "branching_angle_deg": [60, 80], "min_feature_mm": 0.1},
  O([0.24, 0.26, 0.07], [0.14, 0.18, 0.035], 0.50, 0.65, 0.45, 0.3, [0.40, 0.45, 0.08],
    moss_tip_wetness=0.6, note="The most reflective common moss: olive-gold satin sheen on the flat fronds."),
  R(0.4, 0.6, 0.3, 0.12, 3.0, 0.3, 40, "per frond step", wet=1.2, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of glittering wood-moss Hylocomium splendens: flat feathery olive-gold fronds on red stems arranged in "
  "stair-steps, each frond finely twice-divided, glossy, wet.",
  plate="inferred", conf="medium", early=0.15)

E("l1_polytrichum_commune", 1, "Common haircap", "Polytrichum commune", "native",
  (0.10, 0.40), (6, 8, 2, 2),
  "Dark, bottle-brush turf on the wet peat at the foot of the bank and beside the track ditch, with Juncus and Sphagnum; "
  "the stiff dark tufts among the rushes at centre frame.",
  {"stem_length_mm": [100, 400], "stem_diameter_mm": [0.6, 1.0], "stem": "unbranched, wiry, erect",
   "leaf_length_mm": [6, 12], "leaf_width_mm": [0.6, 1.0],
   "leaf_shape": "narrow lance from a pale sheathing base, sharply toothed margin, 30-70 lamellae on the upper face",
   "leaf_angle_deg_wet": [60, 90], "leaf_angle_deg_dry": [10, 25], "phyllotaxis": "spiral, star-shaped from above",
   "capsule": "4-angled box 4-5 mm on a red-brown seta 60-120 mm, golden hairy cap when young",
   "shoot_density_per_cm2": [2, 5], "min_feature_mm": 0.1},
  O([0.045, 0.085, 0.030], [0.030, 0.065, 0.022], 0.55, 0.55, 0.45, 0.25, [0.20, 0.38, 0.06],
    moss_tip_wetness=0.5, note="Leaves spread wide when wet and close against the stem when dry: a shape change, not only a colour change."),
  R(1.5, 0.8, 0.5, 0.20, 2.5, 0.12, 25, "per shoot (water held in leaf sheaths)", wet=0.5, organ="stem"),
  "hybrid_mesh_gspl",
  "Stiff, countable star-shaped shoots: real geometry within 3 m, splats beyond.",
  "Macro of a tuft of common haircap moss Polytrichum commune: stiff dark green unbranched stems 20 cm tall like small "
  "bottle brushes, star-shaped from above, a few with box-shaped capsules on long red stalks.",
  plate="probable", conf="medium", early=0.1)

E("l1_racomitrium_aciculare", 1, "Yellow fringe-moss", "Racomitrium aciculare", "native",
  (0.01, 0.06), (7, 8, 3, 2),
  "On rock that is wet most of the time: the drip-splashed plinth stones under both eaves, the boulder faces beside the "
  "track ditch and wet slate at the roof edge.",
  {"shoot_length_mm": [20, 60], "growth_form": "coarse loose tufts and patches, shoots forked",
   "leaf_length_mm": [2.0, 2.8], "leaf_shape": "broad, tongue-shaped with a rounded, toothed tip and no hair point",
   "leaf_angle": "spreading when wet, twisted and appressed when dry", "colour": "dull dark green to blackish, yellow-green at shoot tips",
   "min_feature_mm": 0.1},
  O([0.060, 0.070, 0.030], [0.030, 0.042, 0.015], 0.75, 0.75, 0.55, 0.2, [0.20, 0.28, 0.05],
    moss_tip_wetness=0.8),
  R(0.5, 0.5, 0.4, 0.04, 3.0, 0.4, 15, "per shoot", wet=1.5, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of yellow fringe-moss Racomitrium aciculare growing on a wet dark rock by a Scottish burn: dull dark green "
  "tufts with blunt rounded leaf tips, dripping.",
  plate="inferred", conf="low", early=0.1)

E("l1_hypnum_cupressiforme", 1, "Cypress-leaved plait-moss", "Hypnum cupressiforme", "native",
  (0.005, 0.04), (6, 4, 4, 4),
  "Smooth plaited mats on the feet and lower 1.5 m of the Sitka trunks, on wall copes, on the mossed boulder at lower "
  "right, and in the valleys of the corrugated tin roof.",
  {"shoot_width_mm": [1.0, 2.0], "shoot_length_mm": [20, 100], "branching": "irregularly pinnate, prostrate, overlapping",
   "leaf_length_mm": [1.5, 2.2], "leaf_shape": "ovate, tapering to a fine tip strongly curled to one side and downward",
   "leaf_arrangement": "closely overlapping like a plait or cypress twig", "mat_thickness_mm": [5, 30],
   "min_feature_mm": 0.1},
  O([0.16, 0.20, 0.06], [0.090, 0.13, 0.030], 0.55, 0.70, 0.50, 0.25, [0.30, 0.40, 0.07],
    moss_tip_wetness=0.6, note="Silky sheen along the plait direction: anisotropic highlight stretched across the shoots."),
  R(0.4, 0.4, 0.3, 0.03, 2.0, 0.5, 12, "per cm2 of mat", wet=1.5, organ="shoot",
    note="Mat is appressed to its substrate; no visible sway."),
  "relightable_gspl", MOSS_WHY,
  "Macro of cypress-leaved plait-moss Hypnum cupressiforme forming a smooth glossy green mat on spruce bark: braided "
  "shoots with tiny leaves all curled the same way, wet.",
  plate="visible", conf="medium", early=0.1)

E("l1_usnea_subfloridana", 1, "Beard lichen", "Usnea subfloridana", "lichen, native",
  (0.03, 0.10), (7, 3, 3, 2),
  "Tufts on the dead lower stubs and outer dead twigs of the foreground Sitkas and on the birch twigs at right, where "
  "light and moving wet air reach.",
  {"thallus_length_mm": [30, 100], "growth_form": "shrubby tuft, becoming pendent, from a single blackened base 2-4 mm",
   "main_branch_diameter_mm": [0.8, 1.5], "terminal_branch_diameter_mm": [0.1, 0.3],
   "branching": "uneven forks at 40-70 degrees plus short perpendicular side branchlets (fibrils) 2-5 mm",
   "surface": "papillae 0.1 mm and powdery isidia-bearing soralia on the outer branches",
   "axis": "tough white elastic central cord, one third of the diameter", "min_feature_mm": 0.1},
  O([0.42, 0.45, 0.33], [0.24, 0.33, 0.17], 0.90, 0.90, 0.20, 0.3, [0.45, 0.50, 0.30],
    hydration_colour_shift="pale grey-green dry, clearly greener and slightly translucent wet as the algal layer shows through",
    note="Against a bright overcast sky each tuft is a dark filigree with a pale translucent rim."),
  R(0.15, 1.2, 0.15, 0.07, 0.3, 0.25, 180, "per tuft (absorbs 2-3 times dry mass)", rho=500, wet=2.0, organ="main branch"),
  "relightable_gspl",
  "Hair-thin branching filaments, sub-pixel everywhere except the macro audit: anisotropic strand splats.",
  "Macro of a beard lichen Usnea subfloridana tuft 6 cm long on a dead spruce twig: pale grey-green wiry branches with "
  "many short side fibrils, blackened at the base, damp.",
  plate="probable", conf="low", early=0.0)

E("l1_parmelia_saxatilis", 1, "Grey crottle", "Parmelia saxatilis", "lichen, native",
  (0.001, 0.005), (7, 4, 3, 3),
  "Grey rosettes on the granite of the cottage walls and chimney, on boulders, on the slates of the old roof and on "
  "the birch stems.",
  {"rosette_diameter_mm": [40, 150], "lobe_width_mm": [2, 4], "lobe_tip": "square-cut (truncate), overlapping",
   "upper_surface": "grey with a white net of raised ridges (pseudocyphellae); coarse grey-brown isidia toward the centre",
   "lower_surface": "black with simple rhizines 1 mm", "thallus_thickness_mm": [0.2, 0.4],
   "relief_mm": [0.2, 1.5], "min_feature_mm": 0.1},
  O([0.36, 0.37, 0.35], [0.20, 0.25, 0.20], 0.92, 0.92, 0.15, 0.0, [0, 0, 0],
    hydration_colour_shift="pale ash-grey dry, grey-green wet",
    note="Stays matte even soaked; on a wet shining wall the rosettes read as dull pale islands."),
  RIGID(0.05, 20, "per cm2 of thallus"),
  "scanned_mesh_marso_pbr",
  "A crust with millimetre relief on rock and bark: lives in the host surface's albedo, normal and displacement maps.",
  "Macro of the foliose lichen Parmelia saxatilis on granite: a flat grey rosette 10 cm across of narrow square-tipped "
  "lobes with a fine white network of ridges, rough brownish centre, wet.",
  plate="probable", conf="low", early=0.0)

E("l1_plagiothecium_undulatum", 1, "Waved silk-moss", "Plagiothecium undulatum", "native",
  (0.01, 0.05), (4, 6, 2, 2),
  "Pale, flat, whitish-green shoots lying on the needle duff deep inside the Sitka stand; the one moss that thrives in "
  "the dark closed plantation.",
  {"shoot_length_mm": [50, 150], "shoot_width_mm": [5, 10], "shoot_form": "flattened like a tapeworm, sparsely forked",
   "leaf_length_mm": [3, 5], "leaf_shape": "ovate, strongly transversely wavy (undulate), overlapping in two rows",
   "colour": "pale whitish-green, the palest moss in the stand", "min_feature_mm": 0.15},
  O([0.40, 0.46, 0.26], [0.26, 0.34, 0.14], 0.50, 0.60, 0.45, 0.3, [0.45, 0.52, 0.22],
    moss_tip_wetness=0.6, note="Its paleness against dark duff is the key cue; it must not be tinted to the same green as the others."),
  R(0.3, 0.5, 0.4, 0.08, 4.0, 0.4, 35, "per shoot", wet=1.5, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of waved silk-moss Plagiothecium undulatum on spruce needle litter: flat pale whitish-green shoots 8 mm wide "
  "with overlapping crinkled leaves, glossy, wet.",
  req=False, plate="inferred", conf="medium", early=0.1)

E("l1_thuidium_tamariscinum", 1, "Common tamarisk-moss", "Thuidium tamariscinum", "native",
  (0.02, 0.08), (4, 6, 4, 4),
  "On the shaded bank foot, around the nurse log and at the bases of the ferns nearest the cottage.",
  {"frond_length_mm": [60, 150], "frond_width_mm": [15, 30], "frond_shape": "triangular, 3 times pinnate, like a tiny fern frond",
   "stem": "dark, wiry, 0.4 mm, with green paraphyllia", "stem_leaf_length_mm": [1.0, 1.4], "ultimate_branch_leaf_mm": [0.3, 0.5],
   "colour": "bright fresh green, yellowish at tips", "min_feature_mm": 0.05},
  O([0.13, 0.22, 0.05], [0.085, 0.16, 0.03], 0.80, 0.85, 0.35, 0.3, [0.28, 0.45, 0.06],
    moss_tip_wetness=0.6),
  R(0.4, 0.4, 0.2, 0.10, 3.0, 0.3, 45, "per frond", wet=1.5, organ="frond stem"),
  "relightable_gspl", MOSS_WHY,
  "Macro of common tamarisk-moss Thuidium tamariscinum: bright green, flat, fern-like triangular fronds three times "
  "divided on dark wiry stems, wet.",
  req=False, plate="inferred", conf="medium", early=0.1)

E("l1_pleurozium_schreberi", 1, "Red-stemmed feather-moss", "Pleurozium schreberi", "native",
  (0.03, 0.12), (6, 5, 2, 2),
  "Under heather and bilberry on the open, drier crest of the bank.",
  {"shoot_length_mm": [70, 150], "stem": "bright red, 0.5 mm, showing through translucent leaves when wet",
   "branching": "regularly pinnate, branches 5-12 mm, blunt-tipped", "leaf_length_mm": [2.0, 2.5],
   "leaf_shape": "broad, concave, blunt, overlapping so shoots look swollen", "min_feature_mm": 0.15},
  O([0.22, 0.26, 0.08], [0.13, 0.19, 0.045], 0.60, 0.70, 0.45, 0.3, [0.38, 0.45, 0.10], moss_tip_wetness=0.6),
  R(0.35, 0.5, 0.4, 0.10, 3.5, 0.35, 30, "per shoot", wet=1.4, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of red-stemmed feather-moss Pleurozium schreberi: plump yellow-green pinnate shoots with blunt branch tips and "
  "a red stem visible through the wet leaves.",
  req=False, plate="inferred", conf="medium", early=0.1)

E("l1_dicranum_majus", 1, "Greater fork-moss", "Dicranum majus", "native",
  (0.04, 0.12), (4, 6, 2, 2),
  "Combed, swept cushions on the nurse log, on stump tops and on the peaty bank under the stand edge.",
  {"shoot_length_mm": [50, 120], "leaf_length_mm": [10, 15], "leaf_width_mm": [0.8, 1.2],
   "leaf_shape": "very long, narrow, sickle-curved, all swept to one side", "stem": "felted with pale rhizoids below",
   "cushion_diameter_mm": [80, 300], "min_feature_mm": 0.1},
  O([0.09, 0.17, 0.045], [0.060, 0.125, 0.030], 0.45, 0.55, 0.50, 0.25, [0.25, 0.42, 0.07],
    moss_tip_wetness=0.6, note="Strong one-directional sheen, like combed wet hair."),
  R(0.5, 0.5, 0.3, 0.08, 4.0, 0.3, 40, "per shoot", wet=1.3, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of a cushion of greater fork-moss Dicranum majus on a rotting log: long narrow glossy green sickle-shaped "
  "leaves 12 mm long all swept the same way.",
  req=False, plate="inferred", conf="medium", early=0.1)

E("l1_mnium_hornum", 1, "Swan's-neck thyme-moss", "Mnium hornum", "native",
  (0.02, 0.05), (4, 6, 3, 4),
  "Dull dark-green turfs on bare peaty soil at the cut face of the bank, on trunk feet and on the rotten ends of logs.",
  {"shoot_length_mm": [20, 50], "leaf_length_mm": [3, 5], "leaf_width_mm": [1.0, 1.5],
   "leaf_shape": "lance-shaped with a toothed, thickened border and a strong midrib, shrivelling when dry",
   "capsule": "nodding, 4-5 mm, on a red seta 25-40 mm bent like a swan's neck", "min_feature_mm": 0.1},
  O([0.050, 0.10, 0.030], [0.032, 0.075, 0.020], 0.70, 0.75, 0.40, 0.2, [0.22, 0.40, 0.06], moss_tip_wetness=0.5),
  R(0.4, 0.4, 0.35, 0.04, 3.0, 0.3, 20, "per shoot", wet=1.2, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of swan's-neck thyme-moss Mnium hornum on a peaty bank: dense dark green turf of upright shoots with "
  "translucent toothed lance-shaped leaves.",
  req=False, plate="inferred", conf="medium", early=0.1)

E("l1_polytrichastrum_formosum", 1, "Bank haircap", "Polytrichastrum formosum", "native",
  (0.05, 0.15), (4, 6, 3, 3),
  "Dark starry patches on the drier duff and peat inside the stand edge and on the foreground bank.",
  {"stem_length_mm": [50, 150], "stem_diameter_mm": [0.4, 0.7], "leaf_length_mm": [6, 10],
   "leaf_shape": "as Polytrichum commune but finer, less sheathing, spreading-recurved when wet",
   "capsule": "5-6 angled, on a yellowish seta 40-70 mm", "shoot_density_per_cm2": [3, 8], "min_feature_mm": 0.1},
  O([0.040, 0.080, 0.028], [0.028, 0.060, 0.020], 0.55, 0.55, 0.45, 0.25, [0.20, 0.36, 0.06], moss_tip_wetness=0.5),
  R(1.2, 0.55, 0.4, 0.10, 2.5, 0.12, 15, "per shoot", wet=0.5, organ="stem"),
  "hybrid_mesh_gspl", "As Polytrichum commune: star-shaped shoots are countable near the camera.",
  "Macro of bank haircap moss Polytrichastrum formosum on a spruce forest floor: dark green starry shoots 8 cm tall "
  "with narrow spreading leaves, wet.",
  req=False, plate="probable", conf="medium", early=0.1)

E("l1_isothecium_myosuroides", 1, "Slender mouse-tail moss", "Isothecium myosuroides", "native",
  (0.01, 0.04), (4, 5, 4, 3),
  "Shaggy grey-green sleeves on the lower trunks and exposed roots of the birches at right and on shaded boulder sides.",
  {"growth_form": "tree-like (dendroid): bare lower stem then a tuft of curved, tapering branches",
   "shoot_length_mm": [15, 40], "branch_diameter_mm": [0.5, 0.8], "leaf_length_mm": [1.0, 1.8],
   "leaf_shape": "narrow, finely pointed, toothed toward the tip", "min_feature_mm": 0.1},
  O([0.12, 0.17, 0.07], [0.070, 0.115, 0.040], 0.70, 0.75, 0.40, 0.2, [0.28, 0.38, 0.08], moss_tip_wetness=0.6),
  R(0.4, 0.4, 0.2, 0.03, 2.5, 0.4, 10, "per cm2 of mat", wet=1.5, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of slender mouse-tail moss Isothecium myosuroides on the base of a birch trunk: small tree-shaped shoots with "
  "curved pointed branches hanging downward, grey-green, wet.",
  req=False, plate="inferred", conf="low", early=0.1)

E("l1_ceratodon_purpureus", 1, "Redshank", "Ceratodon purpureus", "native",
  (0.005, 0.03), (8, 5, 5, 4),
  "Low cushions strung along the valleys and lap joints of the corrugated tin roof and on the slate ridge, with Bryum "
  "capillare; the green and rust-brown streaks down the tin.",
  {"cushion_diameter_mm": [10, 60], "shoot_length_mm": [5, 30], "leaf_length_mm": [1.0, 2.0],
   "leaf_shape": "lance-shaped, keeled, margins rolled back", "seta": "deep red-purple, 10-30 mm, massed in spring, brown remnants in autumn",
   "placement_rule": "only where silt lodges: corrugation valleys, sheet overlaps, behind fixings", "min_feature_mm": 0.1},
  O([0.10, 0.13, 0.045], [0.055, 0.085, 0.025], 0.80, 0.80, 0.40, 0.2, [0.25, 0.32, 0.06], moss_tip_wetness=0.7,
    note="Old cushions are brown-centred with a green rim; that ring is visible from the camera."),
  R(0.4, 0.3, 0.25, 0.02, 2.0, 0.5, 60, "per cushion of 30 mm", wet=2.0, organ="shoot"),
  "relightable_gspl", MOSS_WHY,
  "Macro of small moss cushions of Ceratodon purpureus growing in the valley of a rusty corrugated iron roof sheet, "
  "green rims with brown centres, wet, silt caught around them.",
  req=False, plate="visible", conf="low", early=0.25)

E("l1_hypogymnia_physodes", 1, "Dark crottle / monk's-hood lichen", "Hypogymnia physodes", "lichen, native",
  (0.002, 0.015), (7, 3, 2, 2),
  "The commonest lichen on the dead lower stubs and bare inner twigs of the Sitkas and on the birch branches; grey "
  "sleeves visible on the stubs of the hero trunks.",
  {"lobe_width_mm": [1, 3], "lobe_form": "hollow, puffed, smooth grey lobes; tips lift and burst into lip-shaped soralia",
   "patch_diameter_mm": [20, 80], "lower_surface": "black, wrinkled, no rhizines", "relief_mm": [1, 4],
   "cover_on_dead_stubs_fraction": [0.3, 0.8], "min_feature_mm": 0.2},
  O([0.40, 0.41, 0.38], [0.22, 0.27, 0.21], 0.88, 0.88, 0.20, 0.0, [0, 0, 0],
    hydration_colour_shift="pale grey dry, grey-green wet"),
  RIGID(0.05, 25, "per cm2 of thallus"),
  "scanned_mesh_marso_pbr",
  "Low-relief sleeve on twigs: displacement and albedo on the twig mesh, with lifted lobe tips as small cards only in macro.",
  "Macro of the grey foliose lichen Hypogymnia physodes covering a dead spruce twig: smooth puffy grey lobes 2 mm wide "
  "with upturned powdery tips, black underside showing at the edges, damp.",
  req=False, plate="probable", conf="low", early=0.0)

E("l1_cladonia_coniocraea", 1, "Common powderhorn", "Cladonia coniocraea", "lichen, native",
  (0.005, 0.025), (5, 4, 3, 3),
  "On the rotten wood of the nurse log, stump tops, the wood pile's oldest logs and the peaty bank face.",
  {"podetium_height_mm": [8, 25], "podetium_diameter_mm": [0.8, 1.5], "podetium_shape": "simple tapering horn, pointed or with a very narrow cup",
   "surface": "pale grey-green, powdery (farinose soredia)", "basal_squamules_mm": [1, 4],
   "density_per_cm2": [2, 10], "min_feature_mm": 0.1},
  O([0.38, 0.44, 0.30], [0.22, 0.32, 0.17], 0.95, 0.95, 0.10, 0.2, [0.40, 0.46, 0.28]),
  RIGID(0.1, 4, "per podetium", note="20 mm horns on rotten wood; too short and stiff to sway visibly."),
  "relightable_gspl",
  "Tiny matte horns by the hundred on rotten wood: sub-pixel fuzz, splats; real geometry in macro only.",
  "Macro of the lichen Cladonia coniocraea on rotting wood: dozens of pale grey-green powdery pointed horns 15 mm tall "
  "rising from small leafy scales.",
  req=False, plate="inferred", conf="low", early=0.0)

E("l1_algal_biofilm", 1, "Green algal film", "Desmococcus olivaceus / Trentepohlia spp.", "alga, native",
  (0.0001, 0.0005), (4, 6, 4, 6),
  "The green wash down the north and drip-fed faces of the tin roof, the weatherboards of the workshop, the utility "
  "pole's shaded side and the lower trunks; orange Trentepohlia dusting on the most sheltered bark.",
  {"film_thickness_mm": [0.02, 0.3], "pattern": "follows water: streaks below fixings and laps, fans below drip points, absent on sun- and wind-scoured faces",
   "edge": "feathered over 10-40 mm", "texture": "powdery matte dry, slimy when wet", "min_feature_mm": 0.02},
  O([0.13, 0.19, 0.06], [0.070, 0.115, 0.030], 0.90, 0.90, 0.75, 0.0, [0, 0, 0],
    hydration_colour_shift="dull grey-green dry, vivid dark green and glossy wet",
    note="Dry it is the most matte thing on the roof, wet it is slick; drive roughness from the wetness state, 0.9 down to 0.2."),
  RIGID(0.001, 8, "per cm2"),
  "scanned_mesh_marso_pbr",
  "A stain with no geometry: a flow-simulated mask blended into host materials.",
  "Close photograph of green algal staining running in streaks down weathered corrugated iron and grey timber boards "
  "on the shaded side of an old shed, wet.",
  req=False, plate="visible", conf="low", early=0.0)
