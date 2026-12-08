"""Layer 0: ground substrate, litter and deadwood."""
from common import E, O, RIGID

E("l0_blanket_peat", 0, "Peaty gley / shallow blanket peat", "substrate: Sphagnum-Molinia peat over gleyed till",
  "substrate", (0.0, 0.6), (6, 8, 2, 2),
  "Under the whole foreground bank and the rushy hollow between the bank and the cottage; exposed as black crumb in the "
  "boot-scuffed gaps between bracken stools and at the cut edge of the track.",
  {"structure": "fibrous acrotelm 50-150 mm over amorphous catotelm",
   "fibre_length_mm": [2, 40], "fibre_diameter_mm": [0.05, 0.6],
   "crumb_aggregate_mm": [1, 12], "surface_crack_polygons_mm": [30, 120],
   "embedded_material": "Molinia leaf bases, Sphagnum stems, birch twig fragments, Sitka needles",
   "bulk_density_kg_m3": [90, 250], "saturated_water_content_pct_volume": [85, 94],
   "min_feature_mm": 0.05},
  O([0.045, 0.032, 0.022], [0.012, 0.009, 0.007], 0.92, 0.92, 0.55, 0.0, [0, 0, 0],
    porous_darkening_factor=0.27, standing_water_pools=True,
    note="Saturated peat is almost black; its only highlight is the water film in pores, so the wet look is film coverage, not albedo."),
  RIGID(0.0005, 900, "per cm2 of surface to 10 mm depth (held in pores)",
        note="E is a compressive stiffness for footprints and wheel ruts, about 0.2-1 MPa."),
  "scanned_mesh_marso_pbr",
  "Continuous ground: a displaced 4K PBR surface. Real geometry only for crumbs above 8 mm.",
  "Macro photograph of a freshly cut block of wet black Scottish blanket peat, fibrous upper layer with pale Molinia leaf "
  "bases and Sphagnum stems grading to dense amorphous chocolate-black peat, water beading in the pores.",
  plate="probable", conf="medium")

E("l0_sitka_needle_duff", 0, "Sitka needle duff", "substrate: Picea sitchensis litter (L and F horizons)",
  "substrate", (0.0, 0.08), (2, 5, 2, 2),
  "The whole floor of the closed Sitka stand on the left third of frame and a skirt 2-4 m out from each foreground trunk; "
  "the russet-brown floor visible between the hero trunks.",
  {"needle_length_mm": [12, 25], "needle_width_mm": [0.9, 1.4], "needle_thickness_mm": [0.5, 0.8],
   "needle_cross_section": "flattened rhombic, keeled both faces, sharp spine tip 0.3 mm",
   "areal_density_needles_per_cm2_top_layer": [18, 40], "litter_depth_mm": [20, 80],
   "orientation": "random in plane, 10-15% tilted above 30 degrees where lodged on twigs",
   "admixture": "shed bud scales 3-5 mm, bark flakes 5-30 mm, lichen fragments, white fungal mycelium in the F layer",
   "decay_gradient": "orange-brown on top, grey-brown and fragmenting below 15 mm",
   "min_feature_mm": 0.3},
  O([0.16, 0.085, 0.040], [0.070, 0.035, 0.016], 0.62, 0.62, 0.50, 0.0, [0, 0, 0],
    porous_darkening_factor=0.43,
    note="Wet needles keep a narrow specular line along the keel; that line is what reads as 'wet duff' at grazing headlight angles."),
  RIGID(0.02, 60, "per cm2 of litter surface (film plus capillary water between needles)",
        note="Loose granular mat; individual needles can be kicked by drips but do not sway."),
  "hybrid_mesh_gspl",
  "Top needle layer as real instanced needles within 4 m of camera, one anisotropic splat per needle beyond, over a displaced PBR base.",
  "Top-down macro of the floor of a Scottish Sitka spruce plantation: a dense mat of shed orange-brown spruce needles "
  "12-25 mm long, a few grey bark flakes and a fallen lichen-covered twig, wet from drizzle.",
  plate="visible", conf="medium")

E("l0_granite_walling_stone", 0, "Granite walling stone and field boulders",
  "substrate: Caledonian biotite granite (cottage walls) on Dalradian schist country rock",
  "substrate", (0.0, 2.1), (6, 5, 3, 2),
  "The cottage's rubble walls and chimney, loose boulders half-buried in the bank, and one mossed boulder at the lower right "
  "corner of frame. The brief calls this 'Dalradian granite'; see the geology note in catalog conventions.",
  {"grain_size_mm": [1, 6], "minerals": "grey quartz 30%, white to cream feldspar 55% (phenocrysts to 15 mm), black biotite 10%",
   "block_size_m": [0.15, 0.7], "joint_width_mm": [8, 35], "mortar": "lime mortar, recessed 5-20 mm, largely lost on the weather side",
   "surface_relief_mm": [0.5, 4], "weathering": "feldspar pitted, biotite rust haloes 2-8 mm, rain-washed streaks under the eaves",
   "colonisation": "Parmelia saxatilis and crustose lichens on faces, Racomitrium and Hypnum on caps and ledges",
   "min_feature_mm": 0.5},
  O([0.30, 0.29, 0.27], [0.14, 0.135, 0.125], 0.78, 0.78, 0.65, 0.0, [0, 0, 0],
    porous_darkening_factor=0.47, biotite_glint="specular flakes 0.5-2 mm, roughness 0.25, 10% coverage",
    note="Wet granite darkens by about half and gains a continuous film on the rain side only; the lee side stays matte."),
  RIGID(50.0, 6, "per cm2 (surface film and pits)"),
  "scanned_mesh_marso_pbr",
  "Hard surface with scan-scale relief; meshes with Marso 6-pass PBR are the right tool and already used for the cottage walls.",
  "A single weathered grey biotite granite boulder 40 cm across from a Scottish upland dyke, coarse crystalline grain, "
  "grey foliose lichen rosettes and a cap of dark moss on the upper face, damp.",
  plate="visible", conf="medium")

E("l0_rut_clay", 0, "Muddy rut clay", "substrate: gleyed glacial till slurry in the forestry track ruts",
  "substrate", (0.0, 0.15), (7, 9, 4, 3),
  "The two wheel ruts of the back-left forestry track (track_spline_w), holding standing rainwater; the puddle mask "
  "roi_uv [0.0, 0.58, 0.36, 0.70].",
  {"particle_size": "clay and silt matrix with 2-40 mm subangular schist and greywacke stones",
   "rut_width_mm": [220, 320], "rut_depth_mm": [40, 150], "tread_block_imprint_mm": [25, 45],
   "slurry_skin": "0.5-2 mm glossy fines over firm clay", "desiccation": "none at this season; edges slump",
   "water_colour": "tea-brown from peat tannin, visibility 30-60 mm",
   "min_feature_mm": 0.5},
  O([0.21, 0.16, 0.11], [0.075, 0.055, 0.037], 0.55, 0.55, 0.90, 0.0, [0, 0, 0],
    porous_darkening_factor=0.35, puddle_absorption_per_m=[2.5, 5.0, 11.0],
    note="Slurry is the glossiest natural surface in frame after open water: roughness 0.15-0.25 under the film."),
  RIGID(0.005, 1500, "per cm2 (standing water to 15 mm)",
        note="Viscoplastic; wheels deform it. Out of scope for botany physics, listed for the splash and reflection passes."),
  "scanned_mesh_marso_pbr",
  "Smooth reflective surface: mesh with wetness and puddle masks. Splats would blur the mirror.",
  "Low oblique macro of a rain-filled wheel rut on a Scottish forestry track: glossy grey-brown clay slurry with tyre tread "
  "imprints, small angular stones, and tea-coloured peaty water.",
  plate="visible", conf="medium")

E("l0_nurse_log", 0, "Nurse-log deadwood", "substrate: decay class 3-4 Picea sitchensis windthrow log",
  "substrate", (0.15, 0.45), (3, 6, 3, 3),
  "Fallen stems lying across the slope inside the stand edge at left and one half-buried log on the foreground bank; "
  "the seedbed for Sitka and rowan seedlings and for Dicranum and Hypnum.",
  {"log_diameter_mm": [150, 450], "length_m": [1.5, 6],
   "bark": "sloughing in plates 40-150 mm, 30-60% lost",
   "wood": "brown cubical rot, cracks into 10-30 mm blocks, surface checks 1-3 mm wide",
   "branch_stubs": "whorls every 300-600 mm, stubs 20-120 mm long and 8-25 mm thick",
   "moss_cover_fraction": [0.4, 0.85], "seedlings_per_m": [2, 15],
   "min_feature_mm": 1.0},
  O([0.19, 0.15, 0.11], [0.060, 0.045, 0.032], 0.85, 0.85, 0.40, 0.0, [0, 0, 0],
    porous_darkening_factor=0.31,
    note="Rotten wood soaks like a sponge and almost never shows a film; only sound bark plates carry highlights."),
  RIGID(0.3, 400, "per cm2 to 20 mm depth"),
  "scanned_mesh_marso_pbr",
  "Chunky, individually recognisable object: one sculpted or generated mesh with Marso PBR, moss added on top as its own layer.",
  "A 1.2 m length of rotting, moss-covered Sitka spruce log from a Scottish forest floor, bark falling away in plates to "
  "show brown cubical rot, short broken branch stubs, two tiny spruce seedlings rooted in the moss.",
  plate="probable", conf="medium")

E("l0_fallen_twigs", 0, "Fallen twigs and brash", "substrate: shed Picea and Betula twigs",
  "substrate", (0.0, 0.1), (3, 5, 3, 2),
  "Scattered over the duff and caught in bracken stools across the foreground; denser brash under the hero trunks where "
  "dead lower branches have dropped.",
  {"sitka_twig_diameter_mm": [2, 12], "sitka_twig_length_mm": [80, 600],
   "sitka_twig_surface": "persistent woody pegs (pulvini) 1 mm tall, 2 mm apart in spirals, after the needles fall",
   "birch_twig_diameter_mm": [1, 5], "birch_twig_surface": "dark purple-brown, smooth with pale lenticels 0.5-1 mm",
   "branching_angle_deg": [45, 80], "areal_density_per_m2": [15, 60],
   "epiphytes": "Hypogymnia and Usnea fragments on 30% of Sitka twigs",
   "min_feature_mm": 0.5},
  O([0.12, 0.09, 0.07], [0.045, 0.032, 0.025], 0.70, 0.70, 0.55, 0.0, [0, 0, 0],
    porous_darkening_factor=0.37),
  RIGID(3.0, 25, "per twig of 200 mm (film plus drops hanging from the pegs)",
        note="Rest on the litter; treated as rigid bodies that can be nudged, not swaying rods."),
  "pure_highpoly_mesh",
  "Thin hard cylinders with pegs read badly as splats; a few hundred instanced twig meshes are cheap.",
  "Five fallen dead Sitka spruce twigs laid side by side, grey-brown and needleless, covered in rows of small woody pegs, "
  "one carrying a tuft of grey-green lichen, wet.",
  plate="visible", conf="medium")

E("l0_bracken_litter_mat", 0, "Bracken litter mat", "substrate: collapsed Pteridium aquilinum fronds of previous years",
  "substrate", (0.02, 0.25), (6, 5, 3, 3),
  "The dominant russet surface of the open clearing and the foreground bank between green ferns; several years of "
  "collapsed fronds felted together.",
  {"stipe_diameter_mm": [4, 10], "stipe_length_mm": [300, 1200], "stipe_cross_section": "grooved on the upper face, hollowing with age",
   "pinnule_fragment_mm": [3, 15], "mat_depth_mm": [30, 250], "layering": "this year's fronds russet on top, grey-brown and flattened below",
   "areal_density_stipes_per_m2": [25, 70], "min_feature_mm": 0.5},
  O([0.20, 0.095, 0.040], [0.10, 0.042, 0.018], 0.75, 0.80, 0.30, 0.15, [0.30, 0.10, 0.03],
    porous_darkening_factor=0.48,
    note="Dead pinnules are wettable and soak rather than bead; saturation rises slightly when wet."),
  RIGID(0.5, 120, "per cm2 of mat"),
  "hybrid_mesh_gspl",
  "Stipes as mesh tubes near camera; the felted pinnule mass is a classic sub-pixel fuzz case for relightable splats.",
  "Top-down macro of a wet mat of collapsed dead bracken in autumn: russet-brown fronds and grooved straw-coloured stalks "
  "layered over older grey-brown litter.",
  req=False, plate="visible", conf="medium")

E("l0_birch_leaf_litter", 0, "Birch leaf litter", "substrate: shed Betula leaves",
  "substrate", (0.0, 0.02), (5, 6, 4, 4),
  "A thin scatter of yellow and brown leaves on the bank and on the tin roof valleys below the right-hand birches; "
  "blown into the track ruts.",
  {"leaf_length_mm": [25, 60], "leaf_width_mm": [20, 45], "leaf_thickness_mm": [0.12, 0.18],
   "margin": "doubly serrate, teeth 1-2.5 mm", "petiole_length_mm": [10, 22], "petiole_diameter_mm": [0.5, 0.8],
   "curl": "saddle-curled when dry, flat and stuck down when wet",
   "areal_density_per_m2": [20, 150], "colour_mix": "60% butter yellow, 30% brown-spotted, 10% dark brown",
   "min_feature_mm": 0.1},
  O([0.42, 0.30, 0.05], [0.26, 0.17, 0.03], 0.50, 0.65, 0.70, 0.15, [0.55, 0.40, 0.06]),
  RIGID(0.2, 45, "per leaf (film both faces)",
        note="Loose leaves lift in gusts above about 5 m/s; treat as wind-driven rigid flakes, a separate event."),
  "pure_highpoly_mesh",
  "Each leaf is a recognisable flat shape with a toothed margin and a strong wet highlight; 12-vertex curved leaf meshes.",
  "Nine fallen birch leaves in autumn arranged in a grid, butter-yellow to brown with dark spots, toothed edges, thin "
  "stalks attached, wet.",
  req=False, plate="probable", conf="medium")

E("l0_cone_and_bark_litter", 0, "Sitka cone and bark-flake litter", "substrate: Picea sitchensis cones and bark scales",
  "substrate", (0.0, 0.05), (3, 5, 2, 2),
  "Under and immediately downslope of the hero Sitka trunks.",
  {"cone_length_mm": [55, 100], "cone_diameter_mm": [22, 32],
   "cone_scale": "thin, papery, rhombic 12-18 mm with a wavy, finely toothed tip; 40-60 scales in 5/8 spirals",
   "cone_state": "closed when wet, gaping when dry (hygroscopic scales)",
   "bark_flake_mm": [15, 80], "bark_flake_thickness_mm": [2, 5], "bark_flake_shape": "round-edged scale, purplish-grey outside, cinnamon inside",
   "areal_density_cones_per_m2": [0.5, 6], "min_feature_mm": 0.3},
  O([0.24, 0.15, 0.08], [0.105, 0.060, 0.030], 0.68, 0.72, 0.45, 0.0, [0, 0, 0],
    porous_darkening_factor=0.43),
  RIGID(1.5, 180, "per cone (held between scales)"),
  "scanned_mesh_marso_pbr",
  "Small solid objects with crisp scale overlaps; image-to-3D handles a cone well and it is instanced.",
  "Three fallen Sitka spruce cones, pale brown, 7-9 cm long with thin papery wavy-edged scales, and four purplish-grey "
  "bark flakes showing cinnamon undersides.",
  req=False, plate="inferred", conf="medium")

E("l0_slate_and_drip_gravel", 0, "Slate fragments and eave drip gravel", "substrate: broken roofing slate and washed grit",
  "substrate", (0.0, 0.05), (6, 6, 5, 3),
  "Along both eave drip lines (eave_drip_lines_w) and beside the wood pile: slipped slates, splash-washed grit and a "
  "trench cut by roof run-off.",
  {"slate_fragment_mm": [30, 300], "slate_thickness_mm": [5, 9], "cleavage_step_mm": [0.2, 1.0],
   "grit_grain_mm": [2, 12], "drip_trench_width_mm": [80, 160], "drip_trench_depth_mm": [10, 40],
   "colonisation": "algal film on shaded faces, Bryum and Ceratodon in the grit",
   "min_feature_mm": 0.2},
  O([0.105, 0.11, 0.125], [0.040, 0.042, 0.050], 0.45, 0.45, 0.85, 0.0, [0, 0, 0],
    porous_darkening_factor=0.38,
    note="Slate is the strongest non-water sky mirror in the scene when wet: film roughness about 0.08."),
  RIGID(60.0, 4, "per cm2"),
  "scanned_mesh_marso_pbr",
  "Flat cleaved plates with sharp edges; mesh.",
  "Broken blue-grey Scottish roofing slates and coarse washed grit lying in a shallow rain-cut trench, green algal film on "
  "one slate, wet.",
  req=False, plate="probable", conf="low")

E("l0_track_aggregate", 0, "Forestry track aggregate", "substrate: crushed schist and greywacke road stone",
  "substrate", (0.0, 0.1), (8, 5, 5, 2),
  "The crown and verges of the back-left forestry track between the ruts, with a grassed centre strip.",
  {"stone_size_mm": [5, 60], "shape": "angular, platy schist fragments lying flat",
   "fines": "grey silt filling 40-70% of voids", "centre_strip": "Agrostis and Juncus bufonius with Polytrichum, 300-500 mm wide",
   "min_feature_mm": 1.0},
  O([0.24, 0.23, 0.21], [0.105, 0.10, 0.092], 0.80, 0.80, 0.60, 0.0, [0, 0, 0],
    porous_darkening_factor=0.44, mica_glint="schist faces sparkle at grazing headlight angles, flakes 0.2-1 mm"),
  RIGID(30.0, 30, "per cm2 (voids)"),
  "scanned_mesh_marso_pbr",
  "Ground surface at 15-25 m from camera: displaced PBR plane.",
  "Top-down photograph of a wet Scottish forestry track surface: angular grey crushed schist stones 5-60 mm bedded in "
  "silt, a few spruce needles.",
  req=False, plate="visible", conf="low")
