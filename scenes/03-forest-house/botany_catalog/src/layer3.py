"""Layer 3: ferns and bracken."""
from common import E, O, R

FERN_WHY = ("Fronds are the hero silhouettes at 1.5-4 m from the locked camera: countable pinnae and toothed pinnules "
            "must stay crisp under backlight and cast real serrated shadows, so the frond is mesh. Splats soften exactly "
            "this (wiki/foliage.md). Scales, sori and sub-pinnule fuzz may ride on the mesh as splats.")

E("l3_dryopteris_dilatata", 3, "Broad buckler-fern", "Dryopteris dilatata", "native",
  (0.30, 1.20), (5, 6, 4, 5),
  "The commonest fern at the Sitka stand edge and on the nurse log and stump bases; the arching dark green crowns at "
  "the lower left and lower centre foreground. Benchmark subject S1.",
  {"frond_length_mm": [300, 1200], "blade_shape": "triangular-ovate, widest near the base, 3 times pinnate, arching, tip drooping",
   "stipe_fraction_of_frond": [0.33, 0.5], "stipe_diameter_mm": [3, 6], "stipe_cross_section": "grooved on the upper face",
   "stipe_scales": "dense at the base, lance-shaped 8-15 mm, pale brown with a dark brown central stripe (the diagnostic)",
   "rachis_diameter_mid_mm": [1.5, 2.5], "pinna_pairs": [15, 25], "pinna_angle_deg": [60, 80],
   "lowest_pinna": "asymmetric: the downward-facing basal pinnule is much the longest",
   "pinnule_length_mm": [8, 25], "pinnule_shape": "oblong, pinnately lobed, surface convex (edges turned down)",
   "pinnule_teeth": "each lobe ends in a fine bristle tip 0.3-0.6 mm (spinulose)",
   "sori": "round, 0.8-1.2 mm, in two rows per pinnule, kidney-shaped indusium; dark brown and shedding in autumn",
   "crown": "shuttlecock of 5-12 fronds, outer ones arching to horizontal", "phyllotaxis": "spiral on a short erect rhizome",
   "lamina_thickness_mm": 0.15, "min_feature_mm": 0.3},
  O([0.040, 0.085, 0.028], [0.036, 0.080, 0.026], 0.45, 0.65, 0.65, 0.15, [0.30, 0.55, 0.08],
    senescent_albedo_wet=[0.20, 0.13, 0.030],
    note="Upper face dark, slightly glossy; lower face paler, matte, dotted with sori. Backlit it glows yellow-green with dark vein and sorus dots."),
  R(1.8, 4.5, 0.8, 0.80, 2.5, 0.10, 28, "per pinna (drops hang from pinnule tips)", wet=0.35, organ="stipe and rachis",
    warp_v1_archetype="lady_fern_frond", warp_v1_f1_hz=0.25,
    note="The analytic prior is about four times the 0.25 Hz of the existing Warp archetype; family F12 has an experiment to settle which is right against footage."),
  "pure_highpoly_mesh", FERN_WHY,
  "A single complete frond of broad buckler-fern Dryopteris dilatata pressed flat, upper side: triangular dark green "
  "blade 60 cm long, three times divided, bristle-tipped pinnules, stalk with pale brown scales that have a dark "
  "central stripe.",
  plate="visible", conf="high", early=0.15, late=0.35)

E("l3_dryopteris_filix_mas", 3, "Male-fern", "Dryopteris filix-mas", "native",
  (0.50, 1.30), (5, 6, 5, 5),
  "Upright shuttlecocks on the better-drained bank and at the cottage wall foot; the two tall regular crowns at the "
  "cottage's near corner.",
  {"frond_length_mm": [500, 1300], "blade_shape": "lance-shaped, tapering to both ends, 2 times pinnate, held stiffly at 50-70 degrees",
   "stipe_fraction_of_frond": [0.15, 0.25], "stipe_diameter_mm": [4, 8], "stipe_scales": "sparse, uniformly pale brown",
   "pinna_pairs": [20, 35], "pinna_length_mm": [60, 150], "pinna_angle_deg": [70, 90],
   "pinnule_length_mm": [8, 20], "pinnule_width_mm": [3, 6], "pinnule_shape": "oblong, rounded tip, shallowly toothed round the tip, parallel sides, flat",
   "pinnules_per_pinna_side": [15, 30],
   "sori": "3-6 per pinnule in two rows, 1.2-1.8 mm, kidney-shaped grey indusium",
   "crown": "regular shuttlecock of 6-15 fronds", "min_feature_mm": 0.3},
  O([0.045, 0.095, 0.028], [0.040, 0.088, 0.026], 0.50, 0.65, 0.60, 0.15, [0.32, 0.58, 0.08],
    senescent_albedo_wet=[0.22, 0.15, 0.030]),
  R(2.2, 6.0, 1.0, 0.95, 2.2, 0.10, 32, "per pinna", wet=0.35, organ="stipe and rachis"),
  "pure_highpoly_mesh", FERN_WHY,
  "A single complete frond of male-fern Dryopteris filix-mas pressed flat, upper side: lance-shaped mid-green blade "
  "80 cm long tapering at both ends, twice divided, neat rows of oblong round-tipped pinnules.",
  plate="visible", conf="high", early=0.2, late=0.5)

E("l3_athyrium_filix_femina", 3, "Lady-fern", "Athyrium filix-femina", "native",
  (0.40, 1.20), (5, 7, 5, 6),
  "Wettest spots: the ditch side, the seepage at the bank foot and the drip line behind the workshop. The most "
  "delicate, palest fern; first to yellow and collapse.",
  {"frond_length_mm": [400, 1200], "blade_shape": "lance-shaped, tapering to both ends, 2-3 times pinnate, soft, arching, lacy",
   "stipe_fraction_of_frond": [0.2, 0.3], "stipe_diameter_mm": [3, 6], "stipe_colour": "green or wine-red, swollen dark base, sparse pale scales",
   "pinna_pairs": [25, 40], "pinna_angle_deg": [70, 90],
   "pinnule_length_mm": [4, 15], "pinnule_shape": "narrow, deeply cut into toothed lobes giving a feathery edge",
   "sori": "comma- or J-shaped, 1-1.5 mm, with a fringed flap; the diagnostic against Dryopteris",
   "lamina_thickness_mm": 0.10, "min_feature_mm": 0.2},
  O([0.060, 0.13, 0.035], [0.055, 0.12, 0.032], 0.50, 0.65, 0.55, 0.10, [0.40, 0.68, 0.10],
    senescent_albedo_wet=[0.28, 0.22, 0.035],
    note="Thinnest lamina of the ferns here, so the highest transmission: under the sun-break it is almost luminous."),
  R(1.2, 4.0, 0.7, 0.85, 2.5, 0.10, 22, "per pinna", wet=0.4, organ="stipe and rachis",
    warp_v1_archetype="lady_fern_frond", warp_v1_f1_hz=0.25),
  "pure_highpoly_mesh", FERN_WHY,
  "A single complete frond of lady-fern Athyrium filix-femina pressed flat, upper side: pale fresh green lacy blade "
  "70 cm long tapering at both ends, finely cut feathery pinnules, slender wine-red stalk.",
  plate="probable", conf="high", early=0.4, late=0.9)

E("l3_blechnum_spicant", 3, "Hard-fern", "Blechnum spicant", "native",
  (0.10, 0.50), (5, 6, 3, 3),
  "Leathery evergreen rosettes on the steep peaty bank face, the track cutting and under the Sitka edge; unchanged in "
  "autumn, so it stays dark green among the russet.",
  {"sterile_frond_length_mm": [150, 500], "sterile_frond_width_mm": [20, 50],
   "sterile_frond_shape": "once-divided comb: 30-60 pairs of blunt, untoothed, slightly up-curved segments 3-5 mm wide joined at the base, tapering to both ends",
   "sterile_frond_posture": "spreading flat in a rosette, tips often touching the ground",
   "fertile_frond": "from the rosette centre, erect, 300-700 mm, with far narrower (1-2 mm) widely spaced segments like a fish skeleton; brown and withered by autumn",
   "stipe": "dark purple-brown, 1.5-3 mm, short on sterile fronds", "lamina_thickness_mm": 0.35,
   "fronds_per_rosette": [8, 25], "min_feature_mm": 0.3},
  O([0.030, 0.070, 0.022], [0.027, 0.065, 0.020], 0.25, 0.60, 0.75, 0.35, [0.18, 0.40, 0.05],
    note="Thick, leathery and glossy: a strong highlight on every segment and little transmission."),
  R(2.5, 2.2, 0.6, 0.35, 1.5, 0.12, 9, "per frond (sheds water readily)", wet=0.2, organ="stipe and rachis"),
  "pure_highpoly_mesh", FERN_WHY,
  "A whole hard-fern Blechnum spicant plant dug up: a flat rosette of glossy dark green leathery comb-like fronds 30 cm "
  "long, with two taller upright brown fertile fronds with very narrow segments rising from the centre.",
  plate="probable", conf="high", early=0.1, late=0.15)

E("l3_pteridium_aquilinum", 3, "Bracken", "Pteridium aquilinum", "native",
  (0.60, 2.20), (6, 5, 3, 3),
  "The dominant plant of the open clearing and bank: the russet sheets around the cottage, along the track and across "
  "the foreground. Part of benchmark subject S5.",
  {"frond_height_mm": [600, 2200], "stipe_diameter_base_mm": [5, 12], "stipe_cross_section": "rounded with a groove above; tough, fibrous, straw-yellow when dead, black at ground level",
   "blade_shape": "broadly triangular, 3 times pinnate, held near horizontal on a tall bare stipe; fronds arise singly from a deep creeping rhizome (never a crown)",
   "primary_pinna_pairs": [8, 15], "primary_pinna_length_mm": [200, 700], "primary_pinna_angle_deg": [55, 75],
   "lowest_pinna_pair": "largest, together forming two thirds of the blade",
   "pinnule_length_mm": [5, 15], "pinnule_width_mm": [2, 4], "pinnule_shape": "oblong, blunt, untoothed, margin rolled under, joined at the base to its neighbours; terminal segment long and finger-like",
   "frond_density_per_m2": [8, 30],
   "senescence_geometry": "pinnules curl under and shrink about 15% in width; pinnae droop; the stipe buckles 100-400 mm above ground and the frond lodges on its neighbours",
   "lamina_thickness_mm": 0.25, "min_feature_mm": 0.3},
  O([0.20, 0.095, 0.040], [0.10, 0.042, 0.018], 0.70, 0.78, 0.30, 0.18, [0.35, 0.13, 0.03],
    green_frond_albedo_wet=[0.040, 0.085, 0.025], yellow_frond_albedo_wet=[0.30, 0.22, 0.035],
    note="Albedo given is the dead russet state the plate shows. Dead tissue soaks rather than beads, so wet bracken is darker and more saturated, with highlights only on the stipes."),
  R(4.0, 8.0, 2.5, 1.40, 1.8, 0.09, 55, "per primary pinna (dead tissue absorbs about 60% of its dry mass)", rho=600, wet=0.6, organ="stipe"),
  "hybrid_mesh_gspl",
  "Stipes, rachises and the pinna outlines within 4 m are mesh for silhouette; the felted mass of curled dead pinnules "
  "and everything beyond 4 m is relightable splats.",
  "A single complete dead autumn frond of bracken Pteridium aquilinum pressed flat: large triangular russet-brown "
  "blade 90 cm across, three times divided, small blunt curled pinnules, on a long tough straw-coloured stalk.",
  plate="visible", conf="high", early=0.6, late=0.95)

E("l3_polypodium_vulgare", 3, "Common polypody", "Polypodium vulgare", "native",
  (0.10, 0.40), (5, 5, 3, 3),
  "Epiphytic on the mossy tops of the oldest Sitka and birch boughs, on the wall head and chimney shoulder of the "
  "cottage and on the mossed boulder.",
  {"frond_length_mm": [100, 400], "frond_width_mm": [30, 70],
   "frond_shape": "parallel-sided, once-divided almost to the midrib into 10-25 pairs of blunt, untoothed segments 5-8 mm wide",
   "stipe_diameter_mm": [1.0, 2.0], "stipe_fraction_of_frond": [0.3, 0.5],
   "sori": "round, 1.5-3 mm, bright orange then brown, no indusium, in two rows per segment; conspicuous in autumn",
   "rhizome": "creeping over the surface, 4-6 mm, covered in chestnut scales; fronds arise singly along it",
   "lamina_thickness_mm": 0.30, "min_feature_mm": 0.3},
  O([0.040, 0.090, 0.025], [0.036, 0.084, 0.023], 0.35, 0.60, 0.70, 0.30, [0.25, 0.48, 0.06],
    sorus_albedo=[0.45, 0.18, 0.02]),
  R(2.0, 1.5, 0.6, 0.25, 1.5, 0.12, 12, "per frond", wet=0.25, organ="stipe"),
  "pure_highpoly_mesh", FERN_WHY,
  "Three fronds of common polypody Polypodium vulgare on a piece of creeping scaly rhizome, one turned to show the "
  "underside: leathery green ladder-like fronds 20 cm long with rows of round bright orange spore dots beneath.",
  plate="inferred", conf="medium", early=0.1, late=0.15)

E("l3_dryopteris_affinis", 3, "Scaly male-fern", "Dryopteris affinis agg.", "native",
  (0.60, 1.50), (5, 6, 4, 5),
  "The big, glossy, semi-evergreen shuttlecocks on the foreground bank; the best match for the large bright green "
  "regular crowns at lower centre and lower right of the plate, which stay green while bracken is russet.",
  {"frond_length_mm": [600, 1500], "blade_shape": "as male-fern but stiffer, glossier, 2 times pinnate, held in a tight upright shuttlecock",
   "stipe_fraction_of_frond": [0.12, 0.2], "stipe_diameter_mm": [5, 10],
   "stipe_scales": "very dense golden-brown to orange shaggy scales 10-20 mm clothing the stipe and rachis",
   "pinna_pairs": [25, 40], "pinna_base_mark": "a dark blackish spot where each pinna joins the rachis (the diagnostic)",
   "pinnule_shape": "oblong with a squared-off (truncate) tip and parallel sides, teeth only at the tip corners",
   "pinnule_length_mm": [8, 18], "lamina_thickness_mm": 0.22, "min_feature_mm": 0.3},
  O([0.045, 0.10, 0.025], [0.040, 0.094, 0.023], 0.35, 0.60, 0.70, 0.20, [0.30, 0.56, 0.07],
    scale_albedo_wet=[0.22, 0.10, 0.025],
    note="Yellow-green and glossy above, with golden scaly midribs that catch low warm light: the showpiece under the 2700 K lamp."),
  R(2.8, 7.5, 1.2, 1.05, 2.0, 0.10, 34, "per pinna", wet=0.3, organ="stipe and rachis"),
  "pure_highpoly_mesh", FERN_WHY,
  "A single complete frond of scaly male-fern Dryopteris affinis pressed flat, upper side: glossy yellow-green "
  "lance-shaped blade 90 cm long, square-tipped pinnules, the stalk and midrib shaggy with golden-brown scales, a "
  "dark spot at the base of each pinna.",
  req=False, plate="visible", conf="medium", early=0.1, late=0.2)

E("l3_oreopteris_limbosperma", 3, "Lemon-scented fern", "Oreopteris limbosperma", "native",
  (0.40, 1.00), (6, 7, 3, 4),
  "On the track banks and ditch sides in the open; a signature fern of wet acid western uplands. Turns clear pale "
  "yellow in early autumn before collapsing.",
  {"frond_length_mm": [400, 1000], "blade_shape": "lance-shaped, tapering right down to tiny triangular pinnae at the base; almost no stipe",
   "stipe_fraction_of_frond": [0.03, 0.1], "pinna_pairs": [25, 40],
   "pinna_shape": "deeply cut once into blunt, untoothed lobes 3-4 mm wide", "sori": "small, round, in a row along the very edge of each lobe",
   "lower_surface": "minute yellow glands", "colour": "pale yellow-green", "lamina_thickness_mm": 0.12, "min_feature_mm": 0.3},
  O([0.090, 0.16, 0.035], [0.082, 0.15, 0.032], 0.50, 0.65, 0.55, 0.12, [0.45, 0.68, 0.10],
    senescent_albedo_wet=[0.36, 0.28, 0.035]),
  R(1.5, 4.0, 0.8, 0.75, 2.5, 0.10, 24, "per pinna", wet=0.4, organ="rachis"),
  "pure_highpoly_mesh", FERN_WHY,
  "A single complete frond of lemon-scented fern Oreopteris limbosperma pressed flat: pale yellow-green lance-shaped "
  "blade 60 cm long narrowing gradually to tiny pinnae at the very base, blunt smooth-edged lobes.",
  req=False, plate="inferred", conf="medium", early=0.5, late=0.95)

E("l3_asplenium_trichomanes", 3, "Maidenhair spleenwort", "Asplenium trichomanes", "native",
  (0.05, 0.20), (5, 5, 6, 3),
  "In the lime-mortar joints of the cottage's stone walls and chimney: the mortar is the only base-rich substrate on "
  "the site, so this fern marks the masonry and nothing else.",
  {"frond_length_mm": [50, 200], "frond_width_mm": [8, 15], "rachis": "glossy black-brown wire 0.4-0.7 mm, persisting bare after the pinnae fall",
   "pinna_pairs": [15, 40], "pinna_shape": "small round to oblong discs 3-7 mm, faintly scalloped, in opposite pairs",
   "tuft": "20-60 fronds radiating from a joint", "sori": "linear, 1-2 mm, oblique", "min_feature_mm": 0.2},
  O([0.040, 0.090, 0.028], [0.036, 0.084, 0.026], 0.45, 0.60, 0.55, 0.15, [0.28, 0.50, 0.08],
    rachis_albedo=[0.012, 0.008, 0.006], rachis_roughness=0.2),
  R(3.0, 0.6, 0.3, 0.12, 1.2, 0.12, 3, "per frond", wet=0.3, organ="rachis"),
  "pure_highpoly_mesh",
  "A few dozen tiny tufts on the wall, each a black wire with paired discs: small meshes, a strong realism cue for old lime-mortared masonry.",
  "A tuft of maidenhair spleenwort Asplenium trichomanes growing from a mortar joint in a stone wall: many narrow "
  "fronds 12 cm long, each a glossy black wire with paired small round green leaflets.",
  req=False, plate="inferred", conf="medium", early=0.1, late=0.15)

E("l3_hymenophyllum_wilsonii", 3, "Wilson's filmy-fern", "Hymenophyllum wilsonii", "native, oceanic specialist",
  (0.02, 0.08), (3, 7, 3, 2),
  "Dark, translucent mats on the permanently damp, shaded north face of the largest boulder and on the mossed rock "
  "step by the track ditch. The marker of a truly oceanic west-coast climate.",
  {"frond_length_mm": [20, 80], "frond_width_mm": [8, 15], "lamina": "one cell thick, translucent, dark olive-green, no stomata",
   "frond_shape": "narrow, once-divided with forked segments 1-1.5 mm wide, all bent to one side; fronds arch out and droop from the rock",
   "stipe_diameter_mm": [0.15, 0.3], "rhizome_diameter_mm": 0.2, "indusium": "two untoothed valves 2-3 mm at segment tips",
   "mat_density_fronds_per_dm2": [100, 400], "min_feature_mm": 0.05},
  O([0.035, 0.060, 0.022], [0.030, 0.055, 0.020], 0.30, 0.30, 0.90, 0.02, [0.45, 0.62, 0.20],
    note="Almost pure transmission: a wet film one cell thick. Reads as dark glass against rock and as green stained glass against light."),
  R(0.5, 0.25, 0.15, 0.05, 1.5, 0.25, 5, "per frond (always carries a film)", wet=1.0, organ="stipe"),
  "relightable_gspl",
  "A mat of thousands of translucent film fronds on one boulder face: splats with a strong transmission term; mesh only in macro.",
  "Macro of Wilson's filmy-fern Hymenophyllum wilsonii on a wet shaded rock face: a mat of tiny dark olive translucent "
  "fronds 5 cm long, one cell thick, drooping, glistening.",
  req=False, plate="inferred", conf="low", early=0.05, late=0.05)
