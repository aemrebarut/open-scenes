"""Layer 6: mature canopy trees and snags."""
import math
from common import E, O, R, TREE

E("l6_picea_sitchensis_mature", 6, "Sitka spruce, mature plantation tree", "Picea sitchensis (mature, 35-50 years)",
  "introduced (Pacific North America); plantation crop", (22.0, 38.0), (5, 6, 3, 4),
  "The closed stand filling the left third of frame, the four foreground trunks (site_spec cylinders sitka_trunk_1 to 4, "
  "base radius 0.25-0.36 m) and the dark conifer walls on both sides of the valley.",
  {"dbh_mm": [350, 700], "height_m": [22, 38], "stem": "very straight, slow taper, root buttresses flaring over 0.5-1 m",
   "bark": "thin, purplish-grey to dark brown, breaking into round-edged lifting scales (plates) 50-200 mm across and 3-6 mm thick; fresh scars cinnamon",
   "bark_colonisation": "green algal film and Hypnum on the wet side to 2 m; grey Hypogymnia above",
   "live_crown_fraction": [0.25, 0.4], "branch_whorl_spacing_mm": [400, 800], "branches_per_whorl": [4, 7],
   "crown_branch_angle_from_stem_deg": [70, 100], "crown_shape": "narrow cone with an open, spiky top; upper branches ascending, middle horizontal, lower drooping with upturned tips",
   "needle": "as the sapling but 15-20 mm and darker; shaded needles flatter",
   "cones": "pendent in the top third, 60-100 mm, pale brown, papery wavy-toothed scales",
   "edge_trees": "trees on the clearing edge keep live branches much lower on the lit side than interior trees",
   "min_feature_mm": 0.5},
  O([0.15, 0.11, 0.10], [0.050, 0.035, 0.034], 0.80, 0.80, 0.45, 0.0, [0, 0, 0],
    foliage_albedo_wet=[0.018, 0.036, 0.020], bark_scar_albedo_wet=[0.16, 0.070, 0.035],
    stemflow="wet bark is darkest in vertical runnels 20-60 mm wide below branch stubs, where stemflow concentrates",
    note="Albedo given is the bark, the part the camera sees up close. Wet bark is near-black with broken highlights on plate edges only."),
  TREE(55, 30, 7.5, 0.06, 9, "per needle tip; canopy storage about 1.2-2.0 mm of rain, that is 1.2-2.0 kg per m2 of ground",
       note="Whole-tree sway is slow and, in a closed stand, damped by crown contact with neighbours."),
  "hybrid_mesh_gspl",
  "Trunks, buttresses and main branches as mesh with scanned bark; crown foliage as relightable splats on branch bones; "
  "the far stand as a microflake volume.",
  "A 1.5 m section of the lower trunk of a mature Sitka spruce Picea sitchensis in a Scottish plantation: purplish-grey "
  "bark in round-edged lifting scales, cinnamon patches where scales have fallen, green algae and moss at the base, "
  "broken dead branch stubs, rain-wet.",
  plate="visible", conf="low", early=0.05, late=0.05)

E("l6_picea_dead_lower_stubs", 6, "Sitka spruce, dead lower stubs and brash whorls", "Picea sitchensis (self-pruned dead lower branches)",
  "introduced; plantation crop", (1.0, 14.0), (2, 5, 3, 3),
  "The whorls of bare, grey, broken branches up the foreground trunks from 1 m to the live crown; several cross the "
  "sky and the cables in the upper left of frame. They carry most of the stand's lichens.",
  {"stub_length_mm": [50, 2500], "stub_base_diameter_mm": [10, 40], "whorl_spacing_mm": [400, 800], "stubs_per_whorl": [3, 6],
   "stub_angle_from_stem_deg": [75, 110], "stub_posture": "horizontal to slightly drooping, tips broken square or splintered; never tapering to a fine point",
   "secondary_twigs": "sparse, brittle, at 50-70 degrees, pegged and needleless", "branch_collar": "swollen ring 10-20 mm proud of the bark",
   "surface": "bark mostly lost; silver-grey weathered wood with fine lengthwise checks; pegs persist on finer twigs",
   "epiphyte_cover": "Hypogymnia sleeves 30-80%, Usnea tufts on outer twigs, Platismatia; green algae near the trunk",
   "asymmetry_rule": "no two whorls alike: 20-40% of stubs missing, lengths random, some hanging broken",
   "min_feature_mm": 0.5},
  O([0.30, 0.28, 0.25], [0.105, 0.095, 0.085], 0.85, 0.85, 0.30, 0.0, [0, 0, 0],
    note="Pale grey dry, dark grey-brown wet with pale lichen staying lighter: wet stubs read as dark lines beaded with grey-green."),
  R(8.0, 18.0, 6.0, 1.2, 0.05, 0.03, 60, "per stub (a row of pendant drops along the underside)", rho=550, wet=0.5, organ="dead branch",
    note="Stiff and brittle: almost no sway, but they shed their row of drops together when the trunk is jolted."),
  "pure_highpoly_mesh",
  "Thin hard lines drawn against bright sky: any softness or popping shows at once. Mesh tubes with displaced lichen sleeves.",
  "A dead lower branch of Sitka spruce 80 cm long, broken off square at the tip, silver-grey bare wood with brittle "
  "side twigs covered in small woody pegs, sleeves of grey leafy lichen and two tufts of beard lichen, wet.",
  plate="visible", conf="low", early=1.0, late=1.0)

E("l6_picea_overhang_bough", 6, "Sitka spruce, overhanging weeping bough", "Picea sitchensis (live lower-crown bough)",
  "introduced; plantation crop", (4.0, 12.0), (5, 6, 3, 4),
  "Live boughs of the edge trees reaching into the top-left of frame against the sky and mist, with hanging curtains "
  "of branchlets. Benchmark subject S3.",
  {"bough_length_mm": [1800, 4500], "bough_base_diameter_mm": [25, 70], "bough_posture": "leaves the trunk near horizontal, sags through the middle and lifts at the tip (a shallow S)",
   "secondary_branches": "in two rows along the bough at 50-70 degrees, 300-900 mm long",
   "pendent_branchlets": "third-order shoots hang vertically in curtains 200-600 mm long from the secondaries: the 'weeping' habit of open-grown and edge Sitka",
   "branchlet_diameter_mm": [2, 4], "needle": "15-22 mm; on hanging shoots the needles radiate all round and point toward the shoot tip",
   "foliage_distribution": "needles only on the outer 4-6 years of growth; the inner bough is bare, pegged and lichened",
   "cones": "sometimes 1-3 old open cones hanging near the tip", "min_feature_mm": 0.3},
  O([0.022, 0.042, 0.022], [0.020, 0.040, 0.021], 0.30, 0.55, 0.60, 0.7, [0.10, 0.20, 0.06],
    abaxial_wax_band_albedo=[0.20, 0.26, 0.26],
    note="Seen against overcast sky it is a near-black silhouette whose edge needles each carry a bright drop; under the sun-break the fringe transmits dark olive."),
  R(6.0, 28.0, 4.0, 2.4, 1.5, 0.12, 9, "per needle tip; about 0.5 kg over a 2.4 m bough when saturated", rho=900, wet=0.22, organ="bough",
    pendent_branchlet_pendulum_hz=round(math.sqrt(9.81 / 0.4) / (2 * math.pi), 2),
    warp_v1_archetype="sitka_overhang_bough", warp_v1_f1_hz=1.0,
    note="Two motions superpose: the bough's slow nod and the faster swing of the hanging branchlets, which behave as pendulums about 0.4 m long."),
  "hybrid_mesh_gspl",
  "Bough, secondaries and the silhouette fringe of needles as mesh, so the edge against the sky is exact; interior needle "
  "mass as bone-bound splats; shadows through four transmittance bins.",
  "A live lower bough of Sitka spruce Picea sitchensis 2 m long photographed from below against a white overcast sky: "
  "sagging branch with curtains of hanging needle-covered branchlets, blue-white needle undersides, raindrops hanging "
  "from the needle tips.",
  plate="visible", conf="low", early=0.1, late=0.1)

E("l6_pinus_sylvestris", 6, "Scots pine", "Pinus sylvestris", "native",
  (12.0, 25.0), (7, 6, 2, 2),
  "One or two old, flat-topped trees on the drier knoll on the far side of the clearing, standing out of the spruce "
  "by their orange upper bark and blue-grey, rounded crowns.",
  {"dbh_mm": [300, 700], "height_m": [12, 25],
   "bark_lower": "thick, grey-brown to purplish, deeply fissured into long plates", "bark_upper": "thin, papery, flaking, orange-red (the diagnostic)",
   "crown": "old trees lose the conical shape: bare bole, then heavy twisted limbs carrying flat or domed plates of foliage",
   "needle": "in pairs from a grey sheath 5-8 mm; 40-70 mm long, 1.5-2 mm wide, twisted, stiff, blue-grey-green",
   "needle_retention_years": [2, 3], "shoot": "green-brown, hairless; needles only on the outer 2-3 years so foliage sits in tufts at branch ends",
   "cone": "egg-shaped, 30-70 mm, grey-brown, scales with a small central boss; pointing backward along the shoot",
   "branching_angle_deg": [60, 90], "min_feature_mm": 0.5},
  O([0.035, 0.060, 0.045], [0.032, 0.056, 0.042], 0.35, 0.45, 0.55, 0.9, [0.12, 0.22, 0.10],
    upper_bark_albedo_wet=[0.22, 0.075, 0.025], lower_bark_albedo_wet=[0.055, 0.040, 0.038],
    note="The orange upper bark is the warmest natural colour in the far field and deepens when wet."),
  TREE(45, 18, 6.5, 0.07, 14, "per needle pair (drop held where the pair joins); canopy storage about 1.0 mm"),
  "hybrid_mesh_gspl",
  "At 40 m and beyond: trunk and limbs as mesh, needle tufts as splats (the pairing already recorded in wiki/foliage.md).",
  "A branch tip of Scots pine Pinus sylvestris laid flat: twisted blue-green needles 5 cm long in pairs, one grey-brown "
  "egg-shaped cone, and beside it a flake of thin papery orange-red upper bark.",
  plate="inferred", conf="high", early=0.1, late=0.1)

E("l6_betula_pendula", 6, "Silver birch", "Betula pendula", "native",
  (10.0, 22.0), (7, 5, 4, 4),
  "The white-stemmed trees along the right-hand clearing edge in front of the spruce; in the plate their crowns are "
  "nearly bare and read as fine purple-brown haze over white stems.",
  {"dbh_mm": [150, 400], "height_m": [10, 22],
   "bark": "white, peeling in thin papery horizontal strips, with dark horizontal lenticel lines 20-80 mm long; black diamond-shaped scars below branches; base of old trees black and deeply, ruggedly fissured",
   "crown": "light and open; main branches ascending at 30-45 degrees, then long whip-like branchlets hanging vertically 0.5-2 m",
   "twig": "very thin, 0.8-1.5 mm, dark purple-brown, hairless, rough with pale resin warts",
   "leaf_length_mm": [30, 70], "leaf_shape": "triangular with a long drawn-out point and a straight base; double row of teeth (large teeth each bearing small ones)",
   "petiole_mm": [12, 25], "leaf_motion": "long thin stalks let the leaves flutter in the lightest air",
   "catkins": "male 30-60 mm in twos and threes at twig tips, present all winter; fruiting catkins breaking up, shedding 2 mm winged seeds",
   "phyllotaxis": "alternate, 1/3", "min_feature_mm": 0.3},
  O([0.62, 0.60, 0.55], [0.40, 0.39, 0.35], 0.55, 0.55, 0.50, 0.0, [0, 0, 0],
    autumn_leaf_albedo_wet=[0.38, 0.27, 0.040], twig_albedo_wet=[0.035, 0.018, 0.022], lenticel_albedo_wet=[0.030, 0.025, 0.022],
    peeling_strip="curls 5-40 mm proud of the trunk, translucent, pinkish-tan on the inner face",
    note="Albedo given is the white bark: the brightest natural surface in the scene. Wet it greys only slightly and gains a soft sheen; bare wet twigs en masse give the crown a purple cast."),
  TREE(25, 16, 9.0, 0.05, 6, "per bud on bare twigs; 28 mg per leaf when in leaf; canopy storage about 0.5 mm leafless",
       hanging_branchlet_pendulum_hz=round(math.sqrt(9.81 / 1.2) / (2 * math.pi), 2),
       note="Regression is for conifers and is used here only as a starting value. The hanging branchlets swing as pendulums about 1.2 m long."),
  "hybrid_mesh_gspl",
  "White stems and main limbs as mesh, since the bark detail is seen clearly; the fine twig haze and remaining leaves as "
  "splats with pendulum-bound bones.",
  "A 1 m section of silver birch Betula pendula trunk in a wet Scottish wood: white papery bark peeling in thin "
  "horizontal curls, dark horizontal lines, a black diamond-shaped scar below a branch, grey-green lichen patches.",
  plate="visible", conf="high", early=0.3, late=0.95)

E("l6_alnus_glutinosa", 6, "Alder", "Alnus glutinosa", "native",
  (8.0, 18.0), (5, 8, 6, 6),
  "Lining the burn in the valley floor beyond the cottage, at the foot of the far slope; dark, narrow crowns still "
  "green when the birches have turned.",
  {"dbh_mm": [150, 400], "height_m": [8, 18], "habit": "often several stems from an old stool; narrow, conical when young",
   "bark": "dark grey-brown, fissured into small square plates", "twig": "hairless, sticky when young; buds on short stalks, purple, club-shaped 7-10 mm",
   "leaf_length_mm": [40, 100], "leaf_shape": "racket-shaped: broadest above the middle, tip blunt or notched, coarse wavy teeth, 6-8 pairs of straight veins; dark dull green",
   "petiole_mm": [15, 30], "phyllotaxis": "alternate, 1/3",
   "catkins_and_cones": "next year's male catkins 20-30 mm, dull purple, in threes; this year's woody green cones 10-18 mm ripening black; last year's black cones persisting",
   "autumn_state": "leaves fall green or blackish, without colouring", "min_feature_mm": 0.3},
  O([0.035, 0.070, 0.028], [0.032, 0.065, 0.026], 0.50, 0.65, 0.55, 0.22, [0.25, 0.42, 0.08],
    bark_albedo_wet=[0.035, 0.030, 0.028], cone_albedo_wet=[0.020, 0.016, 0.014]),
  TREE(22, 12, 8.0, 0.06, 80, "per leaf; canopy storage about 0.8 mm in leaf"),
  "relightable_gspl",
  "Only ever seen at 40-80 m through mist: a dark crown mass. Splats, or the far-field microflake volume.",
  "A branch of alder Alnus glutinosa in early autumn laid flat: dark green racket-shaped leaves with notched tips, "
  "stalked purple buds, small woody green and black cones, and tight purple immature catkins.",
  plate="inferred", conf="high", early=0.1, late=0.8)

E("l6_birch_snag_fomes", 6, "Birch snag with hoof fungus", "Betula sp. (standing dead) with Fomes fomentarius",
  "native", (2.0, 8.0), (6, 6, 4, 4),
  "A broken, standing dead birch among the right-hand birches, and one snapped Sitka snag at the stand edge; the "
  "pale bare crown visible mid-right in the plate.",
  {"snag_height_m": [2, 8], "dbh_mm": [150, 300], "top": "snapped, splintered, often hollowing",
   "bark": "white birch bark persists as a tube after the wood inside has rotted; splits lengthwise and gapes",
   "bracket": "hoof-shaped, 80-250 mm across and as tall, hard as wood, concentrically ridged, pale grey to dark grey-brown above with a paler growing rim; pore surface flat, cream-brown, 2-3 pores per mm",
   "brackets_per_snag": [2, 9], "bracket_placement": "scattered up one side, level-bottomed regardless of trunk lean",
   "woodpecker_holes": "round, 45-55 mm, 0-3 per snag", "min_feature_mm": 0.3},
  O([0.30, 0.29, 0.27], [0.14, 0.13, 0.12], 0.75, 0.90, 0.40, 0.0, [0, 0, 0],
    bark_albedo_wet=[0.36, 0.35, 0.31], pore_surface_albedo_wet=[0.22, 0.17, 0.11],
    note="Albedo given is the bracket's upper crust, grey and banded. A wet bracket top carries a soft sheen; the pore surface stays velvet-matte."),
  TREE(22, 6, 3.0, 0.04, 400, "per bracket (water pooled in the ridges of the upper surface)",
       note="A short, stiff, top-snapped stem: effectively static."),
  "scanned_mesh_marso_pbr",
  "A single sculptural hero object with strong surface character; a good candidate for image-to-3D plus Marso PBR.",
  "A standing dead birch trunk in a wet Scottish wood, snapped off at 3 m, white bark splitting, with four large grey "
  "hoof-shaped bracket fungi Fomes fomentarius growing up one side.",
  req=False, plate="probable", conf="low", early=1.0, late=1.0)

E("l6_larix_hybrid", 6, "Hybrid larch", "Larix x marschlinsii", "introduced; plantation crop",
  (18.0, 30.0), (8, 5, 4, 4),
  "A belt planted along the forest road on the far valley side, as is usual in these plantations: the only deciduous "
  "conifer, turning straw-gold. Present only as far-field colour through the mist.",
  {"dbh_mm": [250, 500], "height_m": [18, 30], "crown": "open, conical, branches level then upswept, branchlets hanging",
   "needle": "soft, flat, 20-35 mm, in rosettes of 30-50 on short spur shoots and singly on long shoots",
   "shoot": "pale orange-buff, slightly waxy", "cone": "upright, 25-40 mm, scales curled back at the tip like a rose",
   "autumn_state": "needles turn yellow then orange-gold and fall", "min_feature_mm": 0.5},
  O([0.45, 0.32, 0.060], [0.34, 0.23, 0.045], 0.50, 0.50, 0.40, 0.3, [0.60, 0.45, 0.08],
    green_needle_albedo_wet=[0.060, 0.11, 0.035]),
  TREE(35, 24, 8.0, 0.06, 5, "per needle rosette; canopy storage about 0.9 mm in needle"),
  "relightable_gspl",
  "Far-field colour mass only: splats or microflake volume.",
  "A branch of hybrid larch Larix x marschlinsii in autumn laid flat: soft needles in rosettes turning from green to "
  "straw-gold on pale orange-buff shoots, two small upright cones with curled-back scales.",
  req=False, plate="inferred", conf="low", early=0.3, late=0.95)
