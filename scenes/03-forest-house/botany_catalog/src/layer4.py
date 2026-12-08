"""Layer 4: dwarf shrubs, bramble and climbers."""
from common import E, O, R

E("l4_vaccinium_myrtillus", 4, "Bilberry (blaeberry)", "Vaccinium myrtillus", "native",
  (0.10, 0.50), (6, 6, 2, 2),
  "On the bank crest, the tops of old stumps and boulders and the lit edge of the Sitka stand; bright green angular "
  "twigs with leaves turning red.",
  {"stem_diameter_mm": [1, 4], "twig": "bright green, sharply 3-angled with narrow wings, zig-zag between leaves; remains green all winter",
   "branching_angle_deg": [30, 50], "leaf_length_mm": [10, 30], "leaf_width_mm": [6, 18],
   "leaf_shape": "ovate, pointed, finely saw-toothed, thin, bright green, net-veined", "petiole_mm": [1, 2],
   "phyllotaxis": "alternate, 2-ranked on side shoots", "berry_diameter_mm": [6, 10],
   "berry": "blue-black with a waxy bloom and a flat circular scar at the tip; few left by autumn",
   "autumn_state": "leaves turn scarlet and yellow and drop from the base of each shoot upward",
   "shoot_density_per_dm2": [5, 20], "min_feature_mm": 0.1},
  O([0.065, 0.13, 0.035], [0.060, 0.125, 0.033], 0.45, 0.60, 0.55, 0.12, [0.42, 0.66, 0.10],
    autumn_leaf_albedo_wet=[0.26, 0.030, 0.020], twig_albedo_wet=[0.055, 0.12, 0.030],
    note="Thin leaf: red autumn leaves transmit strongly and glow like embers under the sun-break."),
  R(4.0, 2.5, 0.8, 0.30, 1.5, 0.08, 9, "per leaf", rho=700, wet=0.3, organ="main stem"),
  "hybrid_mesh_gspl",
  "Green angled twigs and the outer leaves as mesh; the dense interior of small leaves as splats bound to the twig bones.",
  "A sprig of bilberry Vaccinium myrtillus in autumn laid flat: bright green sharply angled twigs, small oval "
  "finely toothed leaves partly turned scarlet, two blue-black berries with a waxy bloom.",
  plate="probable", conf="high", early=0.3, late=0.75)

E("l4_calluna_vulgaris", 4, "Heather (ling)", "Calluna vulgaris", "native",
  (0.20, 0.80), (7, 6, 2, 2),
  "On the open, driest parts of the bank crest and the track cutting top, away from the bracken's shade. Flowers "
  "fading from mauve to russet-brown.",
  {"stem_diameter_mm": [1, 8], "stem": "woody, wiry, tortuous, grey-brown bark shredding in strips; older stems lie along the ground then turn up",
   "branching_angle_deg": [25, 45], "leaf_length_mm": [1.5, 3.0], "leaf_shape": "scale-like, triangular in section with two backward-pointing basal spurs",
   "phyllotaxis": "opposite pairs in 4 overlapping ranks along short side shoots, so each shoot looks like a square cord 1.5-2.5 mm thick",
   "flower_length_mm": [3, 4.5], "flower": "4-lobed, the coloured calyx longer than the corolla, in one-sided spikes 30-150 mm",
   "flower_persistence": "dead flowers stay on, papery, turning russet then grey-brown through winter",
   "canopy": "dense, flat-topped, 10000-40000 short shoots per m2", "min_feature_mm": 0.1},
  O([0.050, 0.070, 0.035], [0.040, 0.060, 0.028], 0.65, 0.65, 0.35, 0.3, [0.20, 0.28, 0.08],
    live_flower_albedo=[0.42, 0.20, 0.40], spent_flower_albedo_wet=[0.16, 0.085, 0.060],
    note="A matte, dark, bottle-green mass with a russet-mauve haze of spent flowers at the top; no visible highlights except on beads."),
  R(6.0, 3.0, 0.6, 0.40, 2.0, 0.10, 0.8, "per short shoot of 10 mm; about 1.2 mm of rain stored over the canopy", rho=750, wet=0.35, organ="woody stem"),
  "relightable_gspl",
  "Scale leaves and florets are 2-4 mm: decomposed-PBR splats, as wiki/foliage.md already established for Calluna, on a sparse woody mesh skeleton.",
  "A sprig of heather Calluna vulgaris in early autumn laid flat: wiry woody stems, dense tiny scale-like dark green "
  "leaves in four rows, a one-sided spike of fading mauve and russet-brown papery flowers.",
  plate="inferred", conf="high", early=0.25, late=0.35)

E("l4_erica_cinerea", 4, "Bell heather", "Erica cinerea", "native",
  (0.15, 0.60), (7, 5, 2, 2),
  "Only on the thinnest, driest, sun-facing soil: the rocky top of the track cutting and the crest of the largest "
  "boulder. On this wet site it is rare; Erica tetralix takes its place in the hollow.",
  {"stem_diameter_mm": [1, 5], "leaf_length_mm": [4, 7], "leaf_width_mm": 0.6,
   "leaf_shape": "needle-like, dark glossy bronze-green, edges rolled under to hide the lower face",
   "phyllotaxis": "whorls of 3, with a tuft of small leaves in each axil", "internode_mm": [2, 5],
   "flower_length_mm": [4, 7], "flower": "egg-shaped bell, crimson-purple, in short dense end clusters; fading to rust-brown and persisting",
   "min_feature_mm": 0.1},
  O([0.040, 0.060, 0.030], [0.035, 0.055, 0.027], 0.40, 0.40, 0.50, 0.3, [0.18, 0.28, 0.07],
    live_flower_albedo=[0.40, 0.045, 0.22], spent_flower_albedo_wet=[0.14, 0.060, 0.035]),
  R(6.0, 2.5, 0.6, 0.35, 1.8, 0.10, 1.2, "per whorl", rho=750, wet=0.3, organ="woody stem"),
  "relightable_gspl", "As Calluna: 5 mm needle leaves in whorls, sub-pixel from the camera.",
  "A sprig of bell heather Erica cinerea in early autumn laid flat: wiry stems with whorls of three dark glossy "
  "needle-like leaves and clusters of crimson-purple egg-shaped bells, some faded to rust-brown.",
  plate="inferred", conf="high", early=0.3, late=0.5)

E("l4_erica_tetralix", 4, "Cross-leaved heath", "Erica tetralix", "native",
  (0.15, 0.50), (8, 8, 2, 1),
  "With Sphagnum and Molinia on the wet peat of the hollow and the bank foot: the heath of the wet ground here.",
  {"stem_diameter_mm": [0.8, 3], "leaf_length_mm": [2, 5], "leaf_shape": "narrow, grey-green, downy with long gland-tipped hairs, edges rolled under",
   "phyllotaxis": "whorls of 4 forming a cross seen from above", "internode_mm": [3, 8],
   "flower": "rose-pink inflated bells 6-9 mm in a nodding end cluster of 4-12; browning and persisting",
   "min_feature_mm": 0.1},
  O([0.085, 0.10, 0.075], [0.055, 0.075, 0.048], 0.75, 0.75, 0.25, 0.3, [0.25, 0.32, 0.12],
    live_flower_albedo=[0.62, 0.30, 0.38], spent_flower_albedo_wet=[0.17, 0.085, 0.050],
    note="Grey and downy, so it holds fine beads and looks silvered when wet."),
  R(5.0, 1.8, 0.5, 0.30, 1.5, 0.10, 2.0, "per whorl (hairs hold beads)", rho=700, wet=0.4, organ="woody stem"),
  "relightable_gspl", "As Calluna.",
  "A sprig of cross-leaved heath Erica tetralix laid flat: thin stems with neat cross-shaped whorls of four grey-green "
  "downy leaves and a drooping cluster of rose-pink bells turning brown.",
  req=False, plate="inferred", conf="high", early=0.3, late=0.5)

E("l4_rubus_fruticosus", 4, "Bramble", "Rubus fruticosus agg.", "native",
  (0.50, 2.00), (6, 6, 6, 6),
  "Arching out from the cottage's gable and wood pile, along the old fence line and at the track edge; the dark "
  "evergreen-ish mound at the foot of the pole.",
  {"cane_diameter_mm": [4, 10], "cane_length_mm": [1000, 4000], "cane_cross_section": "5-angled, furrowed, green to dark purple-red on the lit side",
   "cane_posture": "arches up 1-1.5 m then down to root at the tip; second-year canes carry side shoots",
   "prickle_length_mm": [3, 8], "prickle_shape": "broad-based, hooked backward, on the angles, 5-15 per 100 mm",
   "leaf": "palmate, 3-5 leaflets on a prickly stalk 30-80 mm; leaflets oval, pointed, doubly toothed, 40-90 mm, dark green above, pale felted beneath",
   "phyllotaxis": "alternate, 2/5", "fruit": "aggregate of 20-50 drupelets, 15-25 mm, mixed red and glossy black, some mouldy by autumn",
   "autumn_state": "leaves blotched purple, red and yellow but mostly held through winter", "min_feature_mm": 0.3},
  O([0.035, 0.075, 0.025], [0.030, 0.068, 0.022], 0.35, 0.80, 0.70, 0.22, [0.28, 0.50, 0.08],
    underside_albedo=[0.22, 0.26, 0.18], autumn_leaf_albedo_wet=[0.13, 0.030, 0.035], cane_albedo_wet=[0.070, 0.022, 0.028]),
  R(5.0, 7.0, 3.0, 2.20, 1.0, 0.06, 70, "per leaf (large film on the upper face, beads along the teeth)", rho=650, wet=0.25, organ="arching cane",
    note="Long, slow, lightly damped arch: the lowest-frequency shrub motion in the scene and a good visual test of the rod solver."),
  "pure_highpoly_mesh",
  "Large readable leaves, hooked prickles and long arcing canes that cross the cottage wall: all silhouette, all mesh.",
  "A 60 cm length of bramble Rubus fruticosus cane in autumn laid flat: angled purple-red stem with hooked prickles, "
  "three leaves each of five toothed leaflets blotched red and purple, a cluster of red and black berries.",
  plate="probable", conf="high", early=0.2, late=0.4)

E("l4_ulex_europaeus", 4, "Gorse (whin)", "Ulex europaeus", "native",
  (0.80, 2.50), (7, 5, 5, 3),
  "A single dense dark bush on the freely drained track cutting where the road stone gives drainage; it dislikes the "
  "wet peat and deep shade elsewhere on site.",
  {"main_stem_diameter_mm": [10, 60], "shoot": "green, ridged, hairy, 2-3 mm",
   "spine_length_mm": [15, 25], "spine": "rigid, deeply furrowed, green, straight, sharp; primary spines carry shorter secondary spines; every axis ends in a spine",
   "spine_angle_deg": [60, 90], "phyllotaxis": "spiral, spines every 5-10 mm",
   "flower_length_mm": [15, 20], "flower": "pea-type, rich yellow, a sparse scatter in autumn",
   "pod": "black, hairy, 15-20 mm", "interior": "dead brown spines and bare stems behind a 200-400 mm green outer shell",
   "min_feature_mm": 0.2},
  O([0.045, 0.080, 0.035], [0.040, 0.074, 0.032], 0.50, 0.50, 0.50, 0.5, [0.25, 0.42, 0.08],
    flower_albedo=[0.80, 0.55, 0.01], dead_interior_albedo_wet=[0.085, 0.060, 0.035]),
  R(7.0, 12.0, 2.0, 1.20, 2.5, 0.07, 3.5, "per spine (one bead at the tip, one in each fork)", rho=800, wet=0.2, organ="branch"),
  "hybrid_mesh_gspl",
  "Outer spines as mesh for the bristling outline and tip beads; the dead interior as splats.",
  "A branch of gorse Ulex europaeus laid flat: stiff ridged green shoots densely covered with sharp furrowed green "
  "spines 2 cm long, three bright yellow pea flowers, a black hairy pod.",
  plate="inferred", conf="high", early=0.3, late=0.3)

E("l4_lonicera_periclymenum", 4, "Honeysuckle", "Lonicera periclymenum", "native",
  (1.00, 6.00), (5, 6, 5, 5),
  "Twining up the birches at right and the old fence post by the wood pile.",
  {"stem_diameter_mm": [2, 20], "stem": "twines clockwise, constricting its support; old bark grey-brown, shredding in long strips",
   "leaf_length_mm": [30, 70], "leaf_shape": "oval, untoothed, dull dark green above, blue-grey beneath, in opposite pairs",
   "fruit": "tight head of 5-12 glossy red berries 6-8 mm", "autumn_state": "leaves yellowing late; among the last to fall",
   "min_feature_mm": 0.2},
  O([0.045, 0.085, 0.035], [0.040, 0.078, 0.032], 0.50, 0.65, 0.55, 0.2, [0.32, 0.52, 0.10],
    berry_albedo=[0.45, 0.02, 0.01], berry_roughness=0.08),
  R(4.0, 4.0, 1.5, 1.00, 1.0, 0.08, 30, "per leaf", rho=650, wet=0.25, organ="free-hanging stem"),
  "pure_highpoly_mesh",
  "A few twining stems and paired leaves around a trunk: small mesh count, strong story value.",
  "A length of honeysuckle Lonicera periclymenum vine in autumn twined round a birch stem: woody stem with shredding "
  "bark, opposite oval leaves, a tight cluster of glossy red berries.",
  req=False, plate="inferred", conf="high", early=0.2, late=0.6)

E("l4_hedera_helix", 4, "Ivy", "Hedera helix", "native",
  (0.20, 8.00), (4, 5, 7, 6),
  "Climbing the sheltered gable and chimney breast of the cottage, rooted where mortar and midden enrich the soil.",
  {"stem_diameter_mm": [2, 40], "stem": "attached by dense rows of short adhesive rootlets 1-3 mm",
   "juvenile_leaf": "3-5 lobed, 40-100 mm, dark glossy green with pale veins, 2-ranked and pressed flat to the wall as a mosaic",
   "adult_leaf": "unlobed, oval-diamond, on bushy flowering shoots that stand off the wall",
   "flower": "yellow-green globular umbels 20-30 mm in early autumn, visited by late insects",
   "petiole_mm": [20, 80], "lamina_thickness_mm": 0.4, "min_feature_mm": 0.2},
  O([0.025, 0.055, 0.020], [0.022, 0.050, 0.018], 0.20, 0.55, 0.85, 0.4, [0.15, 0.32, 0.05],
    note="The glossiest leaf in the scene: each leaf is a small tilted mirror of the sky, so a wet ivy wall sparkles white on near-black."),
  R(1.0, 1.2, 1.2, 0.06, 8.0, 0.12, 60, "per leaf (sheets and drips from the lobe tips)", rho=700, wet=0.2, organ="petiole",
    note="Stems are fixed to the wall; only the leaves on their stalks tremble, at high frequency and small amplitude."),
  "pure_highpoly_mesh",
  "Flat glossy lobed leaves on a wall that the lamp rakes: each needs a true normal for its highlight.",
  "A length of ivy Hedera helix peeled from a stone wall and laid flat: woody stem with rows of fine clinging "
  "rootlets and dark glossy three-to-five-lobed leaves with pale veins.",
  req=False, plate="inferred", conf="high", early=0.05, late=0.05)

E("l4_rubus_idaeus", 4, "Raspberry", "Rubus idaeus", "native",
  (0.80, 1.60), (6, 5, 5, 5),
  "A thin stand of upright canes at the edge of the old garden ground by the workshop and along the track verge.",
  {"cane_diameter_mm": [4, 8], "cane": "erect, round, pale brown, with fine straight bristle-prickles 1-2 mm, not hooked",
   "leaf": "pinnate, 3-7 leaflets 50-100 mm, toothed, green above and white-felted beneath",
   "autumn_state": "leaves yellow and fall early leaving bare pale canes", "min_feature_mm": 0.2},
  O([0.055, 0.10, 0.035], [0.050, 0.094, 0.032], 0.55, 0.85, 0.45, 0.2, [0.36, 0.56, 0.10],
    underside_albedo=[0.45, 0.48, 0.42], cane_albedo_wet=[0.16, 0.10, 0.060]),
  R(5.0, 6.0, 3.0, 1.30, 0.6, 0.06, 40, "per leaf", rho=600, wet=0.25, organ="cane"),
  "pure_highpoly_mesh",
  "Straight bare canes are thin cylinders: mesh. The white leaf undersides flash in gusts, which needs two-sided materials.",
  "Two raspberry Rubus idaeus canes in autumn laid flat: straight pale brown bristly stems with a few yellowing "
  "pinnate leaves showing white felted undersides.",
  req=False, plate="inferred", conf="medium", early=0.5, late=0.9)
