"""Layer 2: graminoids, rushes and forest-floor herbs."""
from common import E, O, R

GRASS_WHY = ("Blades inside 3 m keep sharp wet glints only as curved mesh ribbons with a V-fold; beyond 3 m the tuft is "
             "sub-pixel and goes to anisotropic splats (distance-tiered, as wiki/foliage.md found).")

E("l2_agrostis_capillaris", 2, "Common bent", "Agrostis capillaris", "native",
  (0.10, 0.70), (6, 5, 4, 4),
  "The fine pale sward of the old in-bye patch between the cottage and the pole, the track verge and centre strip.",
  {"blade_length_mm": [30, 150], "blade_width_mm": [1, 4], "blade_thickness_mm": 0.15, "blade_cross_section": "flat, finely ribbed above",
   "ligule_mm": [0.5, 1.5], "culm_diameter_mm": [0.6, 1.0], "culm_height_mm": [200, 700],
   "panicle": "open, delicate, pyramidal, 30-150 mm, hair-fine branches in whorls at 50-80 degrees; spikelets 2-3 mm, purplish-brown, awnless",
   "tiller_density_per_m2": [3000, 12000], "min_feature_mm": 0.1},
  O([0.090, 0.14, 0.040], [0.080, 0.13, 0.036], 0.45, 0.55, 0.70, 0.15, [0.45, 0.60, 0.10]),
  R(2.5, 0.8, 0.3, 0.45, 0.6, 0.06, 12, "per blade (beads along the ribs)", wet=0.4, organ="flowering culm",
    note="Spent panicles hold a mist of droplets 0.2-0.5 mm on every branch: the 'silver veil' over wet bent grass."),
  "hybrid_mesh_gspl", GRASS_WHY,
  "Whole uprooted plant of common bent grass Agrostis capillaris laid flat: fine narrow leaves, slender stems 40 cm "
  "tall, open airy purplish-brown seed heads with hair-fine branches.",
  plate="probable", conf="high", early=0.35, late=0.55)

E("l2_molinia_caerulea", 2, "Purple moor-grass", "Molinia caerulea", "native",
  (0.30, 1.20), (7, 8, 3, 2),
  "Large tussocks across the wet hollow and the lower bank; the straw-orange arching clumps at centre frame between "
  "the ferns and the cottage.",
  {"tussock_diameter_mm": [200, 600], "tussock_height_mm": [150, 400],
   "blade_length_mm": [200, 600], "blade_width_mm": [3, 10], "blade_shape": "flat, tapering evenly to a long fine point, sparse long hairs",
   "ligule": "a ring of hairs, not a membrane", "culm_diameter_mm": [1.2, 2.5], "culm_height_mm": [400, 1200],
   "culm_feature": "swollen club-shaped basal internode, single node near the base so the stem looks jointless",
   "panicle": "narrow, erect, 100-400 mm, slate-purple spikelets 4-9 mm",
   "autumn_behaviour": "leaves bleach to straw-orange from the tip and break off cleanly at the base over winter",
   "blades_per_tussock": [150, 600], "min_feature_mm": 0.2},
  O([0.42, 0.28, 0.10], [0.24, 0.14, 0.045], 0.50, 0.60, 0.55, 0.2, [0.60, 0.42, 0.12],
    green_fraction_albedo_wet=[0.060, 0.11, 0.035],
    note="Colour is a tip-to-base gradient per blade: orange tip, yellow middle, green base. Not a per-tussock tint."),
  R(3.0, 1.2, 0.2, 0.48, 0.3, 0.05, 35, "per blade", wet=0.4, organ="leaf blade",
    warp_v1_archetype="molinia_tussock_blade", warp_v1_f1_hz=6.5),
  "hybrid_mesh_gspl", GRASS_WHY,
  "A whole tussock of purple moor-grass Molinia caerulea in autumn, dug up with its base: arching flat leaves 50 cm "
  "long turning from green at the base through yellow to straw-orange tips, tall narrow dark purple seed heads.",
  plate="visible", conf="high", early=0.45, late=0.85)

E("l2_deschampsia_flexuosa", 2, "Wavy hair-grass", "Deschampsia flexuosa", "native",
  (0.20, 0.50), (6, 5, 2, 3),
  "Fine dark tufts on the dry crest of the bank under birch and at the Sitka stand edge, among bilberry.",
  {"blade_length_mm": [50, 200], "blade_diameter_mm": [0.3, 0.8], "blade_shape": "bristle-like, tightly inrolled, dark glossy green",
   "culm_diameter_mm": [0.5, 0.9], "culm_height_mm": [200, 500],
   "panicle": "loose, 40-120 mm, branches distinctly wavy (flexuous) and hair-fine; spikelets 4-6 mm, silvery-purple with bent awns",
   "tuft_diameter_mm": [50, 150], "min_feature_mm": 0.1},
  O([0.045, 0.085, 0.030], [0.040, 0.078, 0.027], 0.35, 0.35, 0.60, 0.1, [0.30, 0.48, 0.08]),
  R(3.0, 0.6, 0.25, 0.35, 0.4, 0.06, 6, "per blade", wet=0.3, organ="flowering culm"),
  "hybrid_mesh_gspl", GRASS_WHY,
  "Whole plant of wavy hair-grass Deschampsia flexuosa laid flat: a tuft of dark green thread-like leaves and slender "
  "stems carrying loose silvery-purple seed heads on wavy hair-thin branches.",
  plate="inferred", conf="high", early=0.3, late=0.5)

E("l2_juncus_effusus", 2, "Soft rush", "Juncus effusus", "native",
  (0.30, 1.20), (7, 7, 4, 4),
  "Stiff dark-green clumps in the wet hollow in front of the cottage and along the track ditch; the spiky tufts at "
  "centre frame beside the Molinia.",
  {"stem_length_mm": [300, 1200], "stem_diameter_mm": [1.5, 3.0], "stem_taper": "to a hard sharp point",
   "stem_surface": "smooth, glossy, 40-90 very fine ridges only visible in macro", "stem_pith": "continuous white pith",
   "leaves": "none on the stems; brown glossy sheaths 30-80 mm at the base",
   "inflorescence": "appears to burst from the side of the stem one fifth below the tip (the 'tip' is a bract); loose or tight brown cluster 15-50 mm",
   "stems_per_clump": [40, 300], "splay_angle_deg": [5, 35], "dead_stems": "straw-coloured, kinked at one third height",
   "min_feature_mm": 0.1},
  O([0.050, 0.10, 0.035], [0.045, 0.095, 0.032], 0.25, 0.25, 0.80, 0.4, [0.35, 0.55, 0.10],
    note="Smooth glossy cylinders: each stem carries one long unbroken sky highlight. The strongest specular line of any plant here."),
  R(4.0, 2.5, 0.5, 0.80, 0.05, 0.04, 20, "per stem (drops run down and hang at the inflorescence)", rho=450, wet=0.15, organ="stem"),
  "pure_highpoly_mesh",
  "Smooth tapering cylinders with a continuous highlight: 6-sided tubes are cheap and exact. Splats would break the highlight into beads.",
  "A clump of soft rush Juncus effusus dug up whole: dozens of smooth glossy dark green leafless cylindrical stems 70 cm "
  "tall tapering to sharp points, brown flower clusters emerging from the side near the top, brown sheaths at the base.",
  plate="visible", conf="high", early=0.2, late=0.3)

E("l2_carex_binervis", 2, "Green-ribbed sedge", "Carex binervis", "native",
  (0.30, 1.00), (7, 6, 3, 2),
  "Scattered dark, slightly glaucous tufts on the peaty bank and track cutting, among heather and Molinia.",
  {"blade_length_mm": [100, 300], "blade_width_mm": [2, 6], "blade_cross_section": "keeled, M-shaped fold",
   "blade_colour": "dark green, often with wine-red or purple-brown blotches, dying back orange-brown",
   "stem": "three-angled, smooth, 300-1000 mm, 1.2-2 mm", "female_spikes": "2-4, widely spaced, cylindrical 15-45 mm, lower ones on long stalks",
   "utricle_mm": [3.5, 4.5], "utricle_feature": "purplish-brown with two prominent green side ribs",
   "phyllotaxis": "three-ranked (1/3)", "min_feature_mm": 0.2},
  O([0.050, 0.090, 0.040], [0.045, 0.082, 0.036], 0.40, 0.50, 0.65, 0.15, [0.35, 0.50, 0.10],
    senescent_patch_albedo_wet=[0.16, 0.050, 0.030]),
  R(4.0, 1.6, 0.6, 0.60, 0.4, 0.05, 18, "per blade (water runs to the keel)", wet=0.3, organ="flowering stem"),
  "hybrid_mesh_gspl", GRASS_WHY,
  "Whole plant of green-ribbed sedge Carex binervis laid flat: a tuft of dark green keeled leaves with wine-red "
  "blotches, tall three-angled stems with widely spaced brown cylindrical spikes.",
  plate="inferred", conf="medium", early=0.3, late=0.45)

E("l2_oxalis_acetosella", 2, "Wood-sorrel", "Oxalis acetosella", "native",
  (0.03, 0.10), (4, 6, 4, 4),
  "Fresh green patches on the nurse log, on mossy trunk feet and on the duff at the stand edge where a little side "
  "light enters; the only herb that goes far into the Sitka.",
  {"leaf": "three heart-shaped (obcordate) leaflets 10-20 mm, notched at the tip, folded down along the midrib in rain, cold or dark",
   "leaflet_thickness_mm": 0.12, "petiole_length_mm": [40, 100], "petiole_diameter_mm": [0.4, 0.7],
   "petiole_colour": "pink-tinged, sparsely hairy", "underside": "often purple-flushed",
   "rhizome": "creeping, scaly, 1-2 mm", "leaf_density_per_dm2": [10, 60],
   "state_in_scene": "leaflets half-folded like a closed umbrella under the scene's steady drizzle", "min_feature_mm": 0.1},
  O([0.070, 0.16, 0.040], [0.065, 0.15, 0.037], 0.50, 0.60, 0.50, 0.12, [0.40, 0.68, 0.12],
    note="Thin, bright, highly translucent yellow-green: the brightest green in the stand under backlight."),
  R(0.8, 0.55, 0.45, 0.07, 8.0, 0.15, 14, "per leaf (drops sit in the folded leaflets)", wet=0.5, organ="petiole"),
  "pure_highpoly_mesh",
  "Three crisp heart-shaped leaflets with a fold hinge: tiny meshes, and the rain-folding is an articulated motion splats cannot do.",
  "Macro of wood-sorrel Oxalis acetosella growing from moss on a rotting log: clover-like leaves of three heart-shaped "
  "fresh green leaflets on thin pinkish stalks, the leaflets drooping half-folded in rain.",
  plate="inferred", conf="high", early=0.1, late=0.25)

E("l2_digitalis_purpurea", 2, "Foxglove", "Digitalis purpurea", "native",
  (0.05, 1.50), (6, 6, 4, 5),
  "Disturbed ground: the track cutting, the edge of the wood pile and the bank where a tree has come down. In autumn "
  "as brown seed spikes and grey-green first-year rosettes.",
  {"rosette_diameter_mm": [200, 500], "rosette_leaf_length_mm": [100, 300], "rosette_leaf_width_mm": [40, 110],
   "leaf_shape": "ovate-lance, round-toothed (crenate), wrinkled by sunken net veins, softly grey-hairy beneath, winged stalk",
   "spike_height_mm": [500, 1500], "spike_stem_diameter_mm": [6, 14],
   "autumn_spike": "dead, brown, one-sided row of 20-60 split egg-shaped capsules 12-15 mm, each in a 5-lobed calyx",
   "phyllotaxis": "spiral rosette, 3/8", "hair_length_mm": [0.3, 0.8], "min_feature_mm": 0.2},
  O([0.080, 0.12, 0.050], [0.060, 0.10, 0.038], 0.75, 0.90, 0.25, 0.3, [0.40, 0.55, 0.12],
    dead_spike_albedo_wet=[0.065, 0.045, 0.030],
    note="Hairs trap a silvery air layer and hold round beads: wet rosettes look frosted, not glossy."),
  R(2.0, 10.0, 3.0, 1.10, 0.25, 0.08, 90, "per rosette leaf (beads held by hairs)", rho=350, wet=0.3, organ="dead flower spike"),
  "pure_highpoly_mesh",
  "Large, individually readable leaves and a seed spike that silhouettes: mesh, with hair as a sheen term rather than geometry.",
  "A first-year foxglove Digitalis purpurea rosette dug up whole beside a dead brown seed spike of the same species: "
  "soft grey-green wrinkled round-toothed leaves in a flat rosette, the spike with rows of split brown capsules.",
  plate="inferred", conf="high", early=0.5, late=0.6)

E("l2_urtica_dioica", 2, "Common nettle", "Urtica dioica", "native",
  (0.50, 1.50), (6, 6, 7, 8),
  "Only where the cottage has enriched the ground: behind the wood pile, at the gable foot and around the old midden "
  "by the workshop. It should appear nowhere else on this acid, hungry site.",
  {"stem_height_mm": [500, 1500], "stem_diameter_mm": [3, 7], "stem_cross_section": "four-angled, grooved, fibrous",
   "leaf_length_mm": [40, 120], "leaf_width_mm": [25, 70], "leaf_shape": "heart-based, long-pointed, coarsely saw-toothed, teeth 3-6 mm",
   "phyllotaxis": "opposite pairs, each pair at right angles to the next (decussate)", "internode_mm": [30, 90],
   "stinging_hairs_mm": [1, 2], "petiole_length_mm": [10, 40],
   "inflorescence": "drooping greenish catkin-like tassels 30-100 mm from the upper leaf axils, with seed in autumn",
   "autumn_state": "lower leaves yellowed and shed, stems leaning or collapsed", "min_feature_mm": 0.2},
  O([0.050, 0.11, 0.030], [0.045, 0.10, 0.027], 0.60, 0.70, 0.45, 0.2, [0.35, 0.60, 0.10]),
  R(3.0, 5.0, 2.0, 1.00, 1.2, 0.08, 40, "per leaf", rho=500, wet=0.3, organ="stem"),
  "pure_highpoly_mesh",
  "Opposite toothed leaves on a square stem are countable and silhouetted against the workshop wall under the lamp.",
  "Whole stem of common nettle Urtica dioica in early autumn laid flat: square stem 90 cm tall with opposite pairs of "
  "coarsely toothed heart-shaped leaves, drooping green seed tassels, lower leaves yellowing.",
  plate="inferred", conf="high", early=0.3, late=0.7)

E("l2_holcus_lanatus", 2, "Yorkshire-fog", "Holcus lanatus", "native",
  (0.20, 1.00), (7, 6, 6, 5),
  "Soft grey-green tufts in the old in-bye grass around the cottage and along the track verge.",
  {"blade_length_mm": [50, 200], "blade_width_mm": [3, 10], "blade_surface": "densely soft-hairy both faces, grey-green",
   "sheath": "hairy, pale with pink-purple stripes at the base ('striped pyjamas')", "ligule_mm": [1, 4],
   "culm_height_mm": [200, 1000], "panicle": "soft, dense, 30-200 mm, whitish to pink, bleached straw in autumn",
   "min_feature_mm": 0.1},
  O([0.13, 0.17, 0.085], [0.085, 0.13, 0.055], 0.75, 0.80, 0.30, 0.15, [0.42, 0.55, 0.15],
    note="Velvet hairs hold beads and keep the blade matte: a dull grey-green foil to the glossy rushes."),
  R(2.0, 1.2, 0.4, 0.55, 0.6, 0.07, 30, "per blade (beads on hairs)", wet=0.5, organ="flowering culm"),
  "hybrid_mesh_gspl", GRASS_WHY,
  "Whole plant of Yorkshire-fog grass Holcus lanatus laid flat: soft velvety grey-green leaves, pink-striped sheath "
  "bases, pale bleached soft seed heads.",
  req=False, plate="inferred", conf="high", early=0.35, late=0.55)

E("l2_luzula_sylvatica", 2, "Great wood-rush", "Luzula sylvatica", "native",
  (0.30, 0.80), (4, 5, 4, 4),
  "Bold glossy tussocks on the steep shaded bank face, on rock ledges and under the birches at right; evergreen and "
  "unpalatable, so it survives where deer graze everything else.",
  {"blade_length_mm": [100, 300], "blade_width_mm": [8, 20], "blade_shape": "broad, flat, channelled, tapering to a point; bright glossy green",
   "blade_margin": "fringed with long white wispy hairs 3-8 mm", "tussock_diameter_mm": [200, 500],
   "inflorescence": "loose brown clusters on stems 300-800 mm, spent in autumn", "dead_leaves": "orange-brown, persistent as a skirt",
   "min_feature_mm": 0.1},
  O([0.055, 0.12, 0.030], [0.050, 0.115, 0.028], 0.30, 0.45, 0.75, 0.2, [0.35, 0.58, 0.08]),
  R(3.0, 0.5, 0.3, 0.25, 0.0, 0.08, 60, "per blade (channel holds a runnel)", wet=0.3, organ="leaf blade",
    note="A blade is a flat strip about 0.4 mm thick; rod_diameter_mm is the round rod of equal bending stiffness, not the blade width."),
  "pure_highpoly_mesh",
  "Broad glossy blades with large clean highlights: curved mesh ribbons, with the marginal hairs as a few strand splats.",
  "Whole tussock of great wood-rush Luzula sylvatica: broad glossy bright green strap leaves 25 cm long fringed with "
  "long white hairs, an orange-brown skirt of dead leaves at the base.",
  req=False, plate="probable", conf="medium", early=0.25, late=0.3)

E("l2_galium_saxatile", 2, "Heath bedstraw", "Galium saxatile", "native",
  (0.03, 0.15), (6, 6, 3, 3),
  "Fine mats through the short turf and moss on the open bank and track verge.",
  {"stem_diameter_mm": [0.4, 0.8], "stem_cross_section": "four-angled", "leaf_length_mm": [5, 10], "leaf_width_mm": [1.5, 3],
   "leaf_arrangement": "whorls of 6-8, leaves widest above the middle with a short point and forward-pointing marginal prickles",
   "internode_mm": [8, 25], "mat_diameter_mm": [100, 400], "autumn_state": "flowers over; some shoots blackening",
   "min_feature_mm": 0.1},
  O([0.055, 0.11, 0.035], [0.050, 0.10, 0.032], 0.55, 0.65, 0.45, 0.1, [0.35, 0.55, 0.10]),
  R(1.0, 0.6, 0.4, 0.08, 1.0, 0.15, 4, "per whorl", wet=0.4, organ="stem"),
  "relightable_gspl",
  "Whorled leaves 5-10 mm in a low mat: sub-pixel from the camera, splats; mesh whorls only for macro.",
  "Macro of heath bedstraw Galium saxatile: a mat of thin square stems with neat whorls of six to eight small pointed "
  "leaves, growing through moss.",
  req=False, plate="inferred", conf="high", early=0.2, late=0.35)

E("l2_potentilla_erecta", 2, "Tormentil", "Potentilla erecta", "native",
  (0.05, 0.30), (7, 7, 3, 2),
  "Threaded through the Molinia and heather on the bank; a few last four-petalled yellow flowers in early autumn.",
  {"stem_diameter_mm": [0.6, 1.2], "stem_length_mm": [100, 400], "leaf": "3 leaflets plus 2 leaflet-like stipules so it looks 5-fingered; leaflets 10-20 mm, toothed at the tip",
   "flower_diameter_mm": [7, 11], "petals": "4 (not 5), yellow, notched", "rootstock": "woody, 10-30 mm thick, red inside",
   "autumn_state": "leaves reddening and yellowing", "min_feature_mm": 0.2},
  O([0.060, 0.11, 0.030], [0.055, 0.10, 0.028], 0.55, 0.65, 0.45, 0.12, [0.38, 0.55, 0.08],
    flower_albedo=[0.75, 0.55, 0.02]),
  R(1.5, 0.9, 0.4, 0.25, 0.8, 0.12, 8, "per leaf", wet=0.4, organ="stem"),
  "relightable_gspl",
  "Small leaves scattered through coarser plants; the flowers are single bright splats that should not alias.",
  "Whole plant of tormentil Potentilla erecta laid flat: slender trailing stems, small five-fingered toothed leaves, "
  "two small bright yellow four-petalled flowers.",
  req=False, plate="inferred", conf="high", early=0.3, late=0.6)

E("l2_chamaenerion_angustifolium", 2, "Rosebay willowherb", "Chamaenerion angustifolium", "native",
  (0.80, 1.80), (6, 5, 6, 5),
  "A stand on the disturbed, slightly enriched ground between the track and the cottage and around old brash; in "
  "autumn as red-leaved stems topped with curled, split pods and white seed fluff.",
  {"stem_height_mm": [800, 1800], "stem_diameter_mm": [4, 9], "stem": "unbranched, round, reddish",
   "leaf_length_mm": [50, 150], "leaf_width_mm": [8, 20], "leaf_shape": "willow-like, narrow lance, wavy edge, vein loop running just inside the margin",
   "phyllotaxis": "spiral (alternate), dense, about 3/8",
   "pod_length_mm": [40, 80], "pod_state": "split into 4 valves curling back, releasing seeds with silky white plumes 10-15 mm",
   "autumn_state": "leaves crimson and orange, shedding from the base upward", "min_feature_mm": 0.1},
  O([0.065, 0.10, 0.035], [0.060, 0.092, 0.032], 0.50, 0.60, 0.55, 0.15, [0.40, 0.55, 0.10],
    autumn_leaf_albedo_wet=[0.22, 0.035, 0.025], seed_plume_albedo_dry=[0.80, 0.80, 0.78],
    note="Seed fluff is matted and grey when wet and only opens white in a dry spell; in this scene it is mostly matted."),
  R(3.5, 6.0, 2.0, 1.30, 0.8, 0.07, 22, "per leaf; seed plumes hold 150 mg per pod cluster", rho=450, wet=0.35, organ="stem"),
  "hybrid_mesh_gspl",
  "Stems and leaves as mesh; the seed fluff is the textbook case for soft translucent splats.",
  "Whole stem of rosebay willowherb Chamaenerion angustifolium in autumn laid flat: tall reddish stem with narrow "
  "leaves turned crimson and orange, the top carrying long split curled seed pods and matted white seed fluff.",
  req=False, plate="inferred", conf="high", early=0.6, late=0.95)

E("l2_rumex_acetosa", 2, "Common sorrel", "Rumex acetosa", "native",
  (0.20, 0.80), (7, 5, 5, 4),
  "In the old in-bye grass around the cottage with Holcus and Agrostis.",
  {"leaf_length_mm": [40, 120], "leaf_shape": "arrow-shaped, with two backward-pointing basal lobes; upper leaves clasp the stem",
   "stem_height_mm": [200, 800], "stem_diameter_mm": [2, 4], "inflorescence": "loose rust-red whorled spike with papery 3-winged fruits 3-4 mm",
   "autumn_state": "spikes rust-brown and persistent; leaves red-flushed", "min_feature_mm": 0.2},
  O([0.055, 0.11, 0.030], [0.050, 0.10, 0.028], 0.40, 0.55, 0.60, 0.25, [0.38, 0.58, 0.08],
    fruit_spike_albedo_wet=[0.14, 0.035, 0.020]),
  R(2.5, 3.0, 1.0, 0.55, 0.5, 0.08, 35, "per leaf", rho=500, wet=0.35, organ="flowering stem"),
  "pure_highpoly_mesh",
  "Arrow-shaped leaves and a rust spike are readable shapes in the mid-ground grass.",
  "Whole plant of common sorrel Rumex acetosa laid flat: arrow-shaped green leaves with backward-pointing lobes and a "
  "tall slender rust-red seed spike.",
  req=False, plate="inferred", conf="high", early=0.4, late=0.7)
