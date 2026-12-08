"""Layer 5: understory saplings and the regenerating edge."""
from common import E, O, R

E("l5_picea_sitchensis_sapling", 5, "Sitka spruce sapling", "Picea sitchensis (sapling, 6-10 years)",
  "introduced (Pacific North America); the main plantation tree of western Scotland, regenerating freely",
  (0.30, 3.00), (5, 6, 3, 4),
  "Self-sown on the open bank. The hero sapling at right foreground (site_spec sapling: base_w [4.061, 5.409, -3.102], "
  "1.96 m tall, 0.95 m radius) is benchmark subject S2; smaller seedlings on the nurse log and track verge.",
  {"height_mm": [300, 3000], "stem_base_diameter_mm": [15, 60], "leader_annual_extension_mm": [250, 600],
   "branch_whorls": "one whorl of 4-6 branches per year at the base of each year's leader, plus 3-8 weaker branches between whorls",
   "branch_angle_from_stem_deg": [60, 85], "branch_posture": "lower branches horizontal then upturned at the tip; upper ones ascending",
   "side_shoot_arrangement": "in a flat spray on a horizontal branch, side shoots at 45-60 degrees",
   "shoot": "pale buff to whitish, hairless, deeply grooved between raised woody pegs (pulvini) 1 mm tall on which the needles sit",
   "needle_length_mm": [15, 25], "needle_width_mm": [1.0, 1.5], "needle_thickness_mm": [0.6, 0.9],
   "needle_cross_section": "flattened, keeled; tip a hard, very sharp spine",
   "needle_colour": "upper face bright to dark green, almost no lines; lower face with two broad blue-white wax bands",
   "needle_arrangement": "spiral (8/21), radiating round upright shoots; on side shoots the upper needles lie forward along the shoot and the lower ones part to the sides, so the blue-white undersides show from below",
   "needle_density_per_cm_of_shoot": [10, 16], "needle_retention_years": [4, 6],
   "bud": "blunt, pale brown, 5 mm, resinous", "bark": "thin, grey-brown, smooth with resin blisters",
   "min_feature_mm": 0.3},
  O([0.022, 0.042, 0.022], [0.020, 0.040, 0.021], 0.30, 0.55, 0.60, 0.7, [0.10, 0.20, 0.06],
    abaxial_wax_band_albedo=[0.20, 0.26, 0.26], current_year_needle_albedo_wet=[0.035, 0.070, 0.028],
    shoot_albedo_wet=[0.20, 0.15, 0.085],
    note="Dark and blue-green from above, glaucous from below. Waxy needles bead: each tip holds one hanging drop, so a wet sapling is covered in several thousand points of light under the headlights."),
  R(5.0, 35.0, 5.0, 1.96, 2.0, 0.06, 9, "per needle tip (one pendant drop); about 0.25 kg over the whole 2 m sapling", rho=900, wet=0.28, organ="main stem",
    branch_rod={"E_GPa": 4.0, "rod_diameter_mm": 9.0, "rod_length_m": 0.85},
    warp_v1_archetype="sitka_sapling_bough", warp_v1_f1_hz=5.5),
  "hybrid_mesh_gspl",
  "Stem, branches, pegged shoots and the outer shell of needles as mesh for a prickly, correct outline; the 150 000 or so "
  "interior needles as one anisotropic splat each, bound to branch bones with rotated covariance.",
  "A two-metre Sitka spruce Picea sitchensis sapling, whole tree: conical, whorled branches, stiff sharp blue-green "
  "needles radiating round pale buff shoots, blue-white undersides visible on the lower branches, wet with hanging drops.",
  plate="visible", conf="low", early=0.05, late=0.05)

E("l5_betula_pubescens_sapling", 5, "Downy birch sapling", "Betula pubescens (sapling)", "native",
  (0.50, 4.00), (7, 7, 4, 4),
  "Pioneer regeneration on the wet peat of the clearing edge and the track verge; whippy stems among the bracken at "
  "right and behind the cottage.",
  {"stem_base_diameter_mm": [8, 50], "bark_young": "shiny red-brown with pale horizontal lenticels 2-6 mm; turning dull grey-white later",
   "twig": "dark, 1-2 mm, softly downy, not warty, held stiffly upward or outward (not weeping)",
   "branching_angle_deg": [35, 55], "leaf_length_mm": [25, 55], "leaf_width_mm": [20, 45],
   "leaf_shape": "rounded-oval to diamond, with a short point; coarse single row of even teeth", "petiole_mm": [10, 20],
   "phyllotaxis": "alternate, 1/3 to 2/5", "bud": "5 mm, green-brown, sticky",
   "autumn_state": "leaves butter-yellow, shed from the inner crown outward", "catkins": "next year's male catkins already present, 15-25 mm, stiff, in twos at shoot tips",
   "min_feature_mm": 0.2},
  O([0.42, 0.30, 0.050], [0.36, 0.25, 0.042], 0.50, 0.65, 0.55, 0.14, [0.62, 0.48, 0.07],
    green_leaf_albedo_wet=[0.055, 0.11, 0.030], bark_albedo_wet=[0.075, 0.035, 0.028],
    note="Albedo given is the yellow autumn leaf. Thin and translucent: against the grey valley each leaf is a small yellow lamp."),
  R(4.5, 25.0, 3.0, 3.0, 0.8, 0.05, 28, "per leaf; bare twigs carry a row of drops, about 6 mg each, on every bud", rho=850, wet=0.2, organ="main stem"),
  "hybrid_mesh_gspl",
  "Stems and twigs as mesh; leaves near camera as mesh, the far crown haze of fine twigs and remaining leaves as splats.",
  "A branch of downy birch Betula pubescens in autumn laid flat: dark downy twigs, rounded-diamond butter-yellow "
  "leaves with even teeth, stiff paired immature catkins at the tips.",
  plate="probable", conf="high", early=0.4, late=0.95)

E("l5_sorbus_aucuparia", 5, "Rowan", "Sorbus aucuparia", "native",
  (0.50, 6.00), (6, 6, 3, 4),
  "Bird-sown: on the nurse log, in the lee of the big boulder and at the cottage gable (the traditional doorside "
  "rowan). Scarlet berries and red-orange leaves in early autumn.",
  {"stem_base_diameter_mm": [10, 120], "bark": "smooth, shiny grey with horizontal lenticels",
   "twig": "stout, 3-5 mm, grey-brown; buds large, 10-15 mm, dark purple with grey hairs",
   "leaf": "pinnate, 100-200 mm, of 11-15 leaflets (5-7 pairs and one terminal)",
   "leaflet_length_mm": [30, 60], "leaflet_width_mm": [10, 20], "leaflet_shape": "oblong, sharply saw-toothed except at the base, paler beneath",
   "rachis_diameter_mm": [1.2, 2.0], "phyllotaxis": "alternate, 2/5", "branching_angle_deg": [35, 50],
   "fruit": "flat-topped cluster 80-150 mm across of 30-100 scarlet berries 6-9 mm, each with a small dark star at the tip",
   "autumn_state": "leaflets turn yellow, orange and deep red and drop singly, leaving bare rachises briefly", "min_feature_mm": 0.2},
  O([0.065, 0.11, 0.035], [0.060, 0.10, 0.032], 0.50, 0.65, 0.55, 0.15, [0.40, 0.58, 0.10],
    autumn_leaf_albedo_wet=[0.30, 0.070, 0.020], berry_albedo=[0.55, 0.035, 0.012], berry_roughness=0.10),
  R(5.0, 30.0, 4.0, 3.0, 1.2, 0.05, 55, "per compound leaf; each berry holds one 15 mg drop beneath", rho=800, wet=0.22, organ="main stem"),
  "pure_highpoly_mesh",
  "Compound leaves and berry clusters are legible shapes and the berries need true sphere highlights.",
  "A branch of rowan Sorbus aucuparia in early autumn laid flat: pinnate leaves of thirteen toothed leaflets turning "
  "orange and red, a heavy flat-topped cluster of glossy scarlet berries, large dark hairy buds.",
  plate="inferred", conf="high", early=0.35, late=0.95)

E("l5_salix_caprea", 5, "Goat willow (sallow)", "Salix caprea", "native",
  (1.00, 8.00), (7, 7, 7, 7),
  "A broad, many-stemmed bush on the damp disturbed ground beside the track and at the seepage below the cottage; the "
  "rounded grey-green mass at the track bend.",
  {"stem_base_diameter_mm": [20, 200], "habit": "several stems from the base, wide-forking",
   "twig": "stout, 3-4 mm, yellow-green to red-brown, soon hairless; buds fat, yellow, 4-6 mm",
   "leaf_length_mm": [50, 120], "leaf_width_mm": [25, 80],
   "leaf_shape": "broad oval with a twisted point, wavy untoothed edge; dull dark green and wrinkled above, soft grey-felted beneath with raised net veins",
   "petiole_mm": [8, 20], "phyllotaxis": "alternate, 2/5", "branching_angle_deg": [40, 60],
   "autumn_state": "leaves yellow-brown and black-spotted, falling late", "min_feature_mm": 0.2},
  O([0.050, 0.085, 0.035], [0.045, 0.078, 0.032], 0.65, 0.90, 0.40, 0.25, [0.32, 0.48, 0.10],
    underside_albedo=[0.30, 0.33, 0.28], autumn_leaf_albedo_wet=[0.24, 0.17, 0.035],
    note="Grey felted undersides flash pale when a gust turns the crown: the bush visibly changes tone in wind."),
  R(4.5, 40.0, 5.0, 3.5, 1.5, 0.06, 95, "per leaf (felt underside holds water)", rho=750, wet=0.3, organ="main stem"),
  "hybrid_mesh_gspl",
  "At 15-20 m from camera: woody frame as mesh, leaf mass as two-sided splats so the pale flash survives.",
  "A branch of goat willow Salix caprea in autumn laid flat with one leaf turned over: broad oval wrinkled dull green "
  "leaves, soft grey felted undersides, some leaves yellow-brown with black spots.",
  plate="probable", conf="medium", early=0.3, late=0.9)

E("l5_ilex_aquifolium", 5, "Holly", "Ilex aquifolium", "native",
  (0.50, 5.00), (5, 5, 5, 5),
  "One or two dark, glossy bushes under the birches at right and against the back wall of the cottage; shade-tolerant "
  "and browse-resistant.",
  {"stem_base_diameter_mm": [10, 100], "bark": "smooth, silver-grey; young twigs green",
   "leaf_length_mm": [50, 90], "leaf_width_mm": [25, 45], "lamina_thickness_mm": 0.5,
   "leaf_shape": "stiff, leathery, wavy in three dimensions, with 5-9 spine-teeth per side pointing alternately up and down; upper leaves of tall bushes flatter and less spiny",
   "spine_length_mm": [2, 5], "phyllotaxis": "alternate, 2/5", "petiole_mm": [5, 12],
   "fruit": "red berries 7-10 mm in tight clusters on female bushes", "min_feature_mm": 0.2},
  O([0.020, 0.045, 0.018], [0.018, 0.042, 0.016], 0.12, 0.45, 0.90, 0.5, [0.10, 0.22, 0.04],
    berry_albedo=[0.50, 0.025, 0.012],
    note="Near-black with mirror highlights; with ivy, the hardest specular test in the scene."),
  R(6.0, 25.0, 4.0, 2.5, 2.0, 0.05, 45, "per leaf (drops hang from every downward spine)", rho=850, wet=0.15, organ="main stem"),
  "pure_highpoly_mesh",
  "The three-dimensional wavy spiny leaf cannot be faked: each leaf is a small curved mirror.",
  "A branch of holly Ilex aquifolium laid flat: stiff dark glossy leathery leaves with wavy spiny edges, a cluster of "
  "red berries, smooth green young twigs.",
  req=False, plate="inferred", conf="high", early=0.03, late=0.03)

E("l5_quercus_petraea_sapling", 5, "Sessile oak sapling", "Quercus petraea (sapling)", "native",
  (0.30, 3.00), (6, 6, 3, 4),
  "Jay-planted: a couple of saplings on the bracken bank where the old oakwood this plantation replaced is trying to "
  "return. Leaves bronze and held on the twig into winter.",
  {"stem_base_diameter_mm": [6, 40], "twig": "grey-brown, with a cluster of buds at the tip",
   "leaf_length_mm": [70, 130], "leaf_width_mm": [40, 80],
   "leaf_shape": "5-8 pairs of shallow, even, rounded lobes; wedge-shaped base without ear-lobes; stalk 10-25 mm (the diagnostic against pedunculate oak)",
   "underside": "star-shaped hairs along the midrib", "phyllotaxis": "alternate, 2/5, crowded at shoot tips",
   "autumn_state": "leaves turn tan-bronze and many stay attached, dead and curled, all winter", "min_feature_mm": 0.2},
  O([0.060, 0.10, 0.030], [0.055, 0.094, 0.028], 0.40, 0.60, 0.60, 0.22, [0.36, 0.52, 0.08],
    autumn_leaf_albedo_wet=[0.17, 0.085, 0.030]),
  R(6.0, 20.0, 3.0, 2.0, 1.5, 0.05, 110, "per leaf", rho=900, wet=0.2, organ="main stem"),
  "pure_highpoly_mesh",
  "The lobed leaf is an instantly recognised shape; few plants, so mesh is affordable.",
  "A shoot of sessile oak Quercus petraea in autumn laid flat: lobed leaves on distinct stalks turning from green to "
  "tan-bronze, a cluster of buds at the tip.",
  req=False, plate="inferred", conf="high", early=0.4, late=0.9)
