"""Real-photograph references for every catalog entry.

REFS[id] = (taxon, commons_queries, macro_checkpoints, field_checkpoints)

taxon             clean scientific name for GBIF / iNaturalist, or None for a substrate
commons_queries   extra free-text Wikimedia Commons searches (the taxon category is added automatically)
macro_checkpoints what a real close-up of this species shows; each is a yes/no test a render must also pass
field_checkpoints what real field photos show in wet, overcast light; again yes/no tests
"""

# South-west Scotland and the southern Highlands edge: Galloway to Argyll.
BBOX = {"swlat": 54.6, "swlng": -6.5, "nelat": 57.0, "nelng": -3.5}
MONTHS = [9, 10, 11]
LICENSES_INAT = "cc0,cc-by,cc-by-sa"
LICENSES_GBIF = ["CC0_1_0", "CC_BY_4_0"]

REFS = {
    # ---------------- Layer 0
    "l0_blanket_peat": (None, ["blanket peat cutting Scotland", "peat bank wet close-up", "peat hag Scotland"],
        ["Visible plant fibres and pale leaf bases in the upper layer", "Lower peat is structureless and chocolate-black, not grey or brown soil"],
        ["Wet peat is near-black with highlights only from water in pores", "Bare peat appears in patches between vegetation, never as a clean sheet"]),
    "l0_sitka_needle_duff": (None, ["spruce needle litter forest floor", "Sitka spruce plantation floor Scotland", "conifer needle litter close-up"],
        ["Individual needles 12-25 mm resolvable, randomly oriented", "Bark flakes, twigs and bud scales mixed in; never needles alone"],
        ["Floor is orange-brown to grey-brown and almost bare of green under closed canopy", "Wet duff is darker with thin linear glints, not a glossy sheet"]),
    "l0_granite_walling_stone": (None, ["granite rubble wall Scotland lichen", "granite boulder moss Galloway", "drystane dyke granite lichen"],
        ["Crystals of quartz, feldspar and black mica visible at 1-6 mm", "Lichen rosettes and moss sit on faces and caps, joints darker"],
        ["Wet stone about half as bright as dry, with film on the rain side only", "Mortar joints recessed and partly empty on old walls"]),
    "l0_rut_clay": (None, ["muddy forest track puddle Scotland", "forestry road ruts puddles", "wheel rut mud water"],
        ["Tyre tread blocks imprinted in the slurry", "Stones 2-40 mm embedded, half-coated in fines"],
        ["Rut water mirrors the sky with a brown tint", "Slurry margins glossy, drier crown matte"]),
    "l0_nurse_log": (None, ["nurse log moss seedlings", "rotting spruce log moss Scotland", "deadwood moss covered log conifer forest"],
        ["Bark sloughing in plates with brown cubical rot beneath", "Moss covers the top and seedlings root in it"],
        ["Log half-sunk in litter, not lying cleanly on top", "Branch stubs in whorls, broken"]),
    "l0_fallen_twigs": (None, ["spruce twigs forest floor lichen", "fallen conifer twigs litter", "dead spruce twig pegs"],
        ["Spruce twigs show rows of small pegs after needle fall", "Lichen fragments attached to some twigs"],
        ["Twigs lie at all angles and are partly buried in needles", "Wet twigs dark with pale lichen staying lighter"]),
    "l0_bracken_litter_mat": (None, ["dead bracken autumn Scotland", "bracken litter winter", "Pteridium aquilinum dead fronds"],
        ["Grooved straw-coloured stipes cross a mat of russet pinnule fragments", "Older litter below is grey-brown and flattened"],
        ["Wet dead bracken is saturated russet-brown, not orange", "The mat is lumpy: lodged fronds stand 10-25 cm proud"]),
    "l0_birch_leaf_litter": (None, ["birch leaf litter autumn", "fallen birch leaves wet", "Betula leaves on ground autumn"],
        ["Toothed margin and thin stalk visible on single leaves", "Mix of yellow, brown-spotted and dark brown leaves"],
        ["Wet leaves lie flat and stuck down, reflecting the sky", "Scatter is patchy and thickest in hollows and against obstacles"]),
    "l0_cone_and_bark_litter": ("Picea sitchensis", ["Picea sitchensis cone", "Sitka spruce cones ground", "Sitka spruce bark flakes"],
        ["Cone scales thin, papery, with wavy toothed tips", "Bark flakes round-edged, purplish outside and cinnamon inside"],
        ["Wet cones are closed and darker; dry cones gape", "Cones lie singly, a few per square metre"]),
    "l0_slate_and_drip_gravel": (None, ["broken roofing slate ground", "eaves drip line gravel old cottage", "Scottish slate fragments moss"],
        ["Cleavage steps visible on slate edges", "Grit is washed clean in the drip trench"],
        ["Wet slate mirrors the sky strongly", "Algal film on shaded slate faces"]),
    "l0_track_aggregate": (None, ["forestry track Scotland gravel", "forest road surface crushed stone wet", "unsurfaced forest road Argyll"],
        ["Angular platy stones bedded in silt", "Needles and fines lodged between stones"],
        ["Grassed centre strip between two wheel tracks", "Wet stone darkens; mica faces glint"]),

    # ---------------- Layer 1
    "l1_sphagnum_capillifolium": ("Sphagnum capillifolium", ["Sphagnum capillifolium hummock", "red bog moss close-up"],
        ["Capitula are dense crimson-and-green pom-poms 8-15 mm across", "Individual branches visible, packed tightly"],
        ["Forms rounded hummocks, redder on the exposed top", "Saturated colour only when wet; pale and washed out when dry"]),
    "l1_sphagnum_palustre": ("Sphagnum palustre", ["Sphagnum palustre carpet", "Sphagnum palustre capitulum"],
        ["Large star-shaped heads with fat, swollen, tapering branches", "Pale green to ochre, never red"],
        ["Loose carpet in wet hollows under trees and rushes", "Glistens; water wells up between shoots"]),
    "l1_rhytidiadelphus_loreus": ("Rhytidiadelphus loreus", ["Rhytidiadelphus loreus", "little shaggy moss forest floor"],
        ["Leaves long-pointed and swept to one side", "Red stem visible between leaves"],
        ["Deep, loose, shaggy yellow-green wefts over the forest floor", "Shoot tips hooked downward"]),
    "l1_hylocomium_splendens": ("Hylocomium splendens", ["Hylocomium splendens", "glittering wood moss step"],
        ["Stair-step growth: each frond rises from the back of the last", "Fronds flat and twice or three times feathered on red stems"],
        ["Olive-gold with a satin sheen", "Grows among dwarf shrubs on drier ground"]),
    "l1_polytrichum_commune": ("Polytrichum commune", ["Polytrichum commune", "common haircap moss"],
        ["Star-shaped from above; unbranched stems", "Leaves narrow, toothed, spreading when wet"],
        ["Tall dark bottle-brush turf to 20-40 cm in wet ground", "Box-shaped capsules on long red stalks often present"]),
    "l1_racomitrium_aciculare": ("Racomitrium aciculare", ["Racomitrium aciculare", "Codriophorus acicularis"],
        ["Leaf tips blunt and rounded, no white hair point", "Dark dull green to blackish with yellower tips"],
        ["Grows on rock that is wet or splashed", "Loose coarse tufts, not a smooth cushion"]),
    "l1_hypnum_cupressiforme": ("Hypnum cupressiforme", ["Hypnum cupressiforme", "cypress-leaved plait moss bark"],
        ["Shoots look braided; leaf tips all curl the same way", "Glossy"],
        ["Smooth flat mats on tree bases, walls and roofs", "Mat follows the substrate closely with no tall shoots"]),
    "l1_usnea_subfloridana": ("Usnea subfloridana", ["Usnea subfloridana", "beard lichen twig Scotland"],
        ["Tuft from a single blackened base", "Short perpendicular side fibrils along the branches"],
        ["Pale grey-green tufts on twigs, clearly greener when wet", "On twigs and dead branches in light, humid places"]),
    "l1_parmelia_saxatilis": ("Parmelia saxatilis", ["Parmelia saxatilis", "grey crottle lichen rock"],
        ["White network of ridges on grey, square-tipped lobes", "Coarse brownish isidia toward the centre"],
        ["Flat grey rosettes on acid rock and bark", "Stays matte when the rock around it is wet and shining"]),
    "l1_plagiothecium_undulatum": ("Plagiothecium undulatum", ["Plagiothecium undulatum", "waved silk moss"],
        ["Shoots flattened with crosswise-wavy leaves", "Distinctly pale, whitish green"],
        ["Lies flat on needle litter under conifers", "Paler than every moss around it"]),
    "l1_thuidium_tamariscinum": ("Thuidium tamariscinum", ["Thuidium tamariscinum", "tamarisk moss"],
        ["Frond three times divided like a miniature fern", "Dark wiry stem"],
        ["Bright fresh green flat fronds on shaded banks and logs", "Triangular frond outline visible"]),
    "l1_pleurozium_schreberi": ("Pleurozium schreberi", ["Pleurozium schreberi", "red-stemmed feather moss"],
        ["Bright red stem shows through wet leaves", "Branches blunt-tipped, shoots plump"],
        ["Yellow-green wefts under heather and bilberry", "Regularly pinnate shoots"]),
    "l1_dicranum_majus": ("Dicranum majus", ["Dicranum majus", "greater fork moss"],
        ["Leaves 10-15 mm, sickle-curved, all swept one way", "Glossy"],
        ["Combed-looking cushions on logs, stumps and banks", "One-directional sheen like wet hair"]),
    "l1_mnium_hornum": ("Mnium hornum", ["Mnium hornum", "swan's-neck thyme moss"],
        ["Leaves lance-shaped with a toothed border and midrib", "Translucent when backlit"],
        ["Dull dark green turf on peaty banks and tree bases", "Capsules nod on curved red stalks"]),
    "l1_polytrichastrum_formosum": ("Polytrichastrum formosum", ["Polytrichastrum formosum", "Polytrichum formosum"],
        ["Starry shoots, finer than common haircap", "Leaves spreading and bent back when wet"],
        ["Dark green patches 5-15 cm tall on woodland floor", "Grows on drier ground than Polytrichum commune"]),
    "l1_isothecium_myosuroides": ("Isothecium myosuroides", ["Isothecium myosuroides", "mouse-tail moss tree base"],
        ["Small tree-shaped shoots with curved, tapering branches", "Branch tips point downward on vertical surfaces"],
        ["Shaggy sleeves on lower trunks and rocks", "Grey-green, duller than Hypnum"]),
    "l1_ceratodon_purpureus": ("Ceratodon purpureus", ["Ceratodon purpureus", "moss corrugated iron roof", "moss on tin roof"],
        ["Small cushions, often brown-centred with a green rim", "Red-purple stalks when fruiting"],
        ["Cushions sit only in roof valleys, laps and behind fixings", "Rust and silt stains run below each cushion"]),
    "l1_hypogymnia_physodes": ("Hypogymnia physodes", ["Hypogymnia physodes", "Hypogymnia physodes twig"],
        ["Lobes puffed and hollow, tips upturned and powdery", "Black underside visible at lobe edges"],
        ["Grey sleeves around dead conifer twigs", "Greener when wet"]),
    "l1_cladonia_coniocraea": ("Cladonia coniocraea", ["Cladonia coniocraea", "Cladonia stump lichen horns"],
        ["Pointed, powdery, pale grey-green horns 8-25 mm", "Small leafy scales at the base"],
        ["Crowds of horns on rotting stumps and logs", "Completely matte"]),
    "l1_algal_biofilm": (None, ["green algae corrugated iron shed", "algae stained weatherboard wet", "Trentepohlia bark orange", "green algae tree trunk"],
        ["Film has feathered edges and no relief", "Streaks originate at fixings, laps and drip points"],
        ["Vivid dark green and slick when wet, dull grey-green when dry", "Heaviest on shaded, water-fed faces; absent on scoured ones"]),

    # ---------------- Layer 2
    "l2_agrostis_capillaris": ("Agrostis capillaris", ["Agrostis capillaris panicle", "common bent grass"],
        ["Open pyramidal panicle with hair-fine whorled branches", "Short blunt ligule"],
        ["Fine low sward with a brownish haze of spent seed heads", "Wet panicles carry a veil of tiny droplets"]),
    "l2_molinia_caerulea": ("Molinia caerulea", ["Molinia caerulea autumn", "purple moor grass tussock autumn Scotland"],
        ["Blades flat, tapering to a long fine point", "Ligule is a ring of hairs"],
        ["Tussocks straw-orange in autumn with green bases", "Each blade grades from orange tip to green base"]),
    "l2_deschampsia_flexuosa": ("Deschampsia flexuosa", ["Deschampsia flexuosa", "Avenella flexuosa", "wavy hair grass"],
        ["Leaves thread-like and dark glossy green", "Panicle branches visibly wavy"],
        ["Fine dark tufts on dry acid ground under trees", "Silvery-purple seed heads shimmer above the tuft"]),
    "l2_juncus_effusus": ("Juncus effusus", ["Juncus effusus", "soft rush clump"],
        ["Stems smooth, glossy and leafless", "Flower cluster emerges from the side of the stem below the tip"],
        ["Stiff dark green clumps with some straw-coloured dead stems", "Each stem carries one long unbroken highlight"]),
    "l2_carex_binervis": ("Carex binervis", ["Carex binervis", "green-ribbed sedge"],
        ["Fruits with two prominent green side ribs", "Spikes cylindrical and widely spaced on the stem"],
        ["Dark green keeled leaves often blotched wine-red", "Tufted, on heathy and peaty ground"]),
    "l2_oxalis_acetosella": ("Oxalis acetosella", ["Oxalis acetosella", "wood sorrel leaves moss"],
        ["Three heart-shaped leaflets per leaf, notched at the tip", "Thin pinkish stalks"],
        ["Leaflets fold down along the midrib in rain or dull light", "Fresh yellow-green on moss, logs and trunk bases"]),
    "l2_digitalis_purpurea": ("Digitalis purpurea", ["Digitalis purpurea rosette", "foxglove seed head autumn", "Digitalis purpurea first year"],
        ["Rosette leaves wrinkled, round-toothed and softly grey-hairy", "Dead spike has a one-sided row of split capsules"],
        ["Wet rosettes look frosted with beads, not glossy", "Grows on disturbed ground and banks"]),
    "l2_urtica_dioica": ("Urtica dioica", ["Urtica dioica autumn", "stinging nettle seed"],
        ["Leaves in opposite pairs, coarsely saw-toothed", "Stem square with stinging hairs"],
        ["Stands lean and collapse in autumn, lower leaves yellow", "Drooping green seed tassels at upper leaf joints"]),
    "l2_holcus_lanatus": ("Holcus lanatus", ["Holcus lanatus", "Yorkshire fog grass"],
        ["Leaves velvety and grey-green", "Sheath bases pale with pink stripes"],
        ["Soft, matte tufts with bleached seed heads", "Beads sit on the hairs"]),
    "l2_luzula_sylvatica": ("Luzula sylvatica", ["Luzula sylvatica", "great wood-rush"],
        ["Leaf margins fringed with long white hairs", "Blades broad, channelled and glossy"],
        ["Bold bright green tussocks on shaded banks", "Skirt of orange-brown dead leaves"]),
    "l2_galium_saxatile": ("Galium saxatile", ["Galium saxatile", "heath bedstraw"],
        ["Whorls of 6-8 small leaves, widest above the middle", "Square thin stems"],
        ["Low mats through moss and short turf", "Some shoots blackening in autumn"]),
    "l2_potentilla_erecta": ("Potentilla erecta", ["Potentilla erecta", "tormentil"],
        ["Flowers with four notched yellow petals", "Leaves look five-fingered"],
        ["Slender stems threaded through grass and heather", "Leaves reddening in autumn"]),
    "l2_chamaenerion_angustifolium": ("Chamaenerion angustifolium", ["Chamaenerion angustifolium autumn", "Epilobium angustifolium seed", "rosebay willowherb autumn"],
        ["Pods split into four curling valves with white plumed seeds", "Leaves narrow with a vein loop inside the margin"],
        ["Stems with crimson and orange leaves in autumn", "Seed fluff matted and grey when wet"]),
    "l2_rumex_acetosa": ("Rumex acetosa", ["Rumex acetosa", "common sorrel"],
        ["Arrow-shaped leaves with backward-pointing basal lobes", "Papery three-winged fruits"],
        ["Slender rust-red spikes standing above grass", "Leaves red-flushed in autumn"]),

    # ---------------- Layer 3
    "l3_dryopteris_dilatata": ("Dryopteris dilatata", ["Dryopteris dilatata frond", "Dryopteris dilatata stipe scales", "broad buckler fern"],
        ["Stipe scales pale with a dark central stripe", "Pinnules convex with fine bristle-tipped teeth", "Blade triangular and three times divided"],
        ["Arching dark green crowns with drooping tips", "Wet fronds hang lower, drops at pinnule tips", "Some fronds yellowing or brown-edged in autumn"]),
    "l3_dryopteris_filix_mas": ("Dryopteris filix-mas", ["Dryopteris filix-mas frond", "male fern"],
        ["Pinnules oblong and round-tipped with parallel sides", "Kidney-shaped sorus covers in two rows per pinnule"],
        ["Regular upright shuttlecock", "Blade lance-shaped, tapering to both ends"]),
    "l3_athyrium_filix_femina": ("Athyrium filix-femina", ["Athyrium filix-femina frond", "lady fern sori"],
        ["Sori comma- or J-shaped", "Pinnules finely cut, feathery"],
        ["Pale, soft, lacy fronds, often with a red stalk", "Yellows and collapses early in autumn"]),
    "l3_blechnum_spicant": ("Blechnum spicant", ["Blechnum spicant", "Struthiopteris spicant", "hard fern"],
        ["Sterile fronds comb-like with untoothed segments", "Fertile fronds erect with much narrower segments"],
        ["Flat glossy dark green rosettes on banks", "Unchanged and green in autumn among russet bracken"]),
    "l3_pteridium_aquilinum": ("Pteridium aquilinum", ["Pteridium aquilinum autumn", "bracken autumn Scotland", "dead bracken frond"],
        ["Pinnules blunt, untoothed, margins rolled under", "Frond three times divided on a long bare stalk"],
        ["Russet-brown sheets across open ground in autumn", "Dead fronds buckle and lodge on each other at varying heights", "Fronds arise singly, never in a shuttlecock"]),
    "l3_polypodium_vulgare": ("Polypodium vulgare", ["Polypodium vulgare", "polypody epiphyte branch moss"],
        ["Round orange-brown sori in two rows, no cover", "Frond once-divided into blunt untoothed segments"],
        ["Grows from moss on boughs, walls and rocks", "Fronds arise singly along a creeping scaly rhizome"]),
    "l3_dryopteris_affinis": ("Dryopteris affinis", ["Dryopteris affinis", "scaly male fern", "Dryopteris affinis rachis scales"],
        ["Dark spot where each pinna joins the midrib", "Stalk and midrib shaggy with golden-brown scales", "Pinnule tips squared off"],
        ["Large glossy yellow-green shuttlecocks", "Still green when bracken has turned russet"]),
    "l3_oreopteris_limbosperma": ("Oreopteris limbosperma", ["Oreopteris limbosperma", "lemon-scented fern"],
        ["Pinnae shrink to tiny triangles at the base of the frond", "Sori along the very edge of each lobe"],
        ["Pale yellow-green shuttlecocks on banks and ditch sides", "Clear pale yellow in early autumn"]),
    "l3_asplenium_trichomanes": ("Asplenium trichomanes", ["Asplenium trichomanes wall", "maidenhair spleenwort mortar"],
        ["Glossy black wire-like midrib", "Paired small round leaflets"],
        ["Tufts rooted in mortar joints", "Old bare black midribs persist in the tuft"]),
    "l3_hymenophyllum_wilsonii": ("Hymenophyllum wilsonii", ["Hymenophyllum wilsonii", "Wilson's filmy fern"],
        ["Fronds translucent, one cell thick", "Segments bent to one side"],
        ["Dark olive mats on wet shaded rock", "Glistening with a permanent water film"]),

    # ---------------- Layer 4
    "l4_vaccinium_myrtillus": ("Vaccinium myrtillus", ["Vaccinium myrtillus autumn", "bilberry autumn leaves", "blaeberry Scotland"],
        ["Twigs bright green and sharply angled", "Leaves finely saw-toothed"],
        ["Leaves scarlet and yellow in autumn on green twigs", "Low dense patches on banks, stumps and boulders"]),
    "l4_calluna_vulgaris": ("Calluna vulgaris", ["Calluna vulgaris autumn", "heather faded flowers", "ling heather close-up"],
        ["Scale leaves in four overlapping rows", "Spent flowers papery and russet, still attached"],
        ["Matte dark green mass with a russet-mauve haze on top", "Woody wiry stems visible at the base"]),
    "l4_erica_cinerea": ("Erica cinerea", ["Erica cinerea", "bell heather"],
        ["Leaves in whorls of three with tufts in the joints", "Egg-shaped bells in end clusters"],
        ["Dark bronze-green on dry rocky ground", "Faded bells rust-brown"]),
    "l4_erica_tetralix": ("Erica tetralix", ["Erica tetralix", "cross-leaved heath"],
        ["Leaves in whorls of four forming a cross", "Grey-green and downy"],
        ["Nodding cluster of pink bells, browning in autumn", "Grows with Sphagnum on wet peat"]),
    "l4_rubus_fruticosus": ("Rubus fruticosus", ["Rubus fruticosus autumn", "bramble autumn leaves", "blackberry cane prickles"],
        ["Hooked prickles on angled canes", "Leaves of 3-5 doubly toothed leaflets"],
        ["Long arching canes rooting at the tip", "Leaves blotched purple and red; red and black fruit together"]),
    "l4_ulex_europaeus": ("Ulex europaeus", ["Ulex europaeus", "gorse spines close-up"],
        ["Spines furrowed, green and branched", "Every shoot ends in a spine"],
        ["Dense dark bush, brown and dead inside", "A few yellow flowers at any season"]),
    "l4_lonicera_periclymenum": ("Lonicera periclymenum", ["Lonicera periclymenum berries", "honeysuckle twining stem"],
        ["Opposite untoothed oval leaves", "Tight head of glossy red berries"],
        ["Stems twine and constrict their support", "Bark shredding in strips"]),
    "l4_hedera_helix": ("Hedera helix", ["Hedera helix wall", "ivy stone wall wet"],
        ["Lobed dark leaves with pale veins", "Clinging rootlets along the stem"],
        ["Leaves lie flat to the wall as a mosaic", "Each wet leaf mirrors the sky"]),
    "l4_rubus_idaeus": ("Rubus idaeus", ["Rubus idaeus", "wild raspberry canes autumn"],
        ["Canes round with fine straight bristles, not hooks", "Leaflets white-felted beneath"],
        ["Upright pale canes, leaves yellowing early", "Thin stands on disturbed ground"]),

    # ---------------- Layer 5
    "l5_picea_sitchensis_sapling": ("Picea sitchensis", ["Picea sitchensis sapling", "Sitka spruce regeneration", "Picea sitchensis needles", "Sitka spruce shoot"],
        ["Needles sit on raised woody pegs on a pale buff shoot", "Needle underside has two blue-white bands", "Needle tips sharply pointed"],
        ["Conical sapling with distinct yearly whorls", "Blue-green cast, paler from below", "Wet needle tips each hold a drop"]),
    "l5_betula_pubescens_sapling": ("Betula pubescens", ["Betula pubescens", "downy birch autumn", "Betula pubescens leaf"],
        ["Leaves rounded-diamond with a single row of even teeth", "Twigs downy and not warty"],
        ["Young bark red-brown and shiny with pale lenticels", "Yellow leaves thinning from the inside of the crown outward"]),
    "l5_sorbus_aucuparia": ("Sorbus aucuparia", ["Sorbus aucuparia berries", "rowan autumn Scotland"],
        ["Pinnate leaf of 11-15 toothed leaflets", "Berries scarlet with a dark star at the tip"],
        ["Flat-topped berry clusters bending the twigs", "Leaves yellow, orange and red together"]),
    "l5_salix_caprea": ("Salix caprea", ["Salix caprea leaves", "goat willow autumn"],
        ["Broad oval leaf with a twisted tip", "Underside grey-felted with raised veins"],
        ["Many-stemmed rounded bush on damp ground", "Pale undersides show when wind turns the leaves"]),
    "l5_ilex_aquifolium": ("Ilex aquifolium", ["Ilex aquifolium", "holly woodland Scotland"],
        ["Spines point alternately up and down along a wavy edge", "Leaf thick and leathery"],
        ["Near-black glossy foliage with white sky highlights", "Smooth silver-grey stems"]),
    "l5_quercus_petraea_sapling": ("Quercus petraea", ["Quercus petraea leaf", "sessile oak sapling autumn"],
        ["Leaf on a distinct stalk with a wedge-shaped base", "Lobes shallow, even and rounded"],
        ["Leaves tan-bronze and many still attached", "Buds clustered at shoot tips"]),

    # ---------------- Layer 6
    "l6_picea_sitchensis_mature": ("Picea sitchensis", ["Picea sitchensis bark", "Sitka spruce plantation Scotland", "Sitka spruce trunk"],
        ["Bark in round-edged lifting scales, purplish-grey", "Cinnamon scars where scales have fallen"],
        ["Straight trunks with whorls of dead stubs below the live crown", "Wet bark near-black with darker stemflow runnels", "Green algae and moss on the trunk base"]),
    "l6_picea_dead_lower_stubs": ("Picea sitchensis", ["Sitka spruce dead branches lichen", "spruce plantation dead lower branches", "conifer plantation interior Scotland"],
        ["Bare grey wood with brittle pegged side twigs", "Grey lichen sleeves and beard lichen tufts"],
        ["Stubs horizontal, broken square, in irregular whorls", "Dark lines against the sky with drops along the underside"]),
    "l6_picea_overhang_bough": ("Picea sitchensis", ["Sitka spruce branch", "Picea sitchensis foliage", "spruce branch raindrops", "spruce bough from below sky"],
        ["Hanging branchlets with needles all round", "Blue-white undersides visible from below"],
        ["Bough sags then lifts at the tip", "Curtains of branchlets hang vertically", "Against sky: near-black with bright drops on edge needles"]),
    "l6_pinus_sylvestris": ("Pinus sylvestris", ["Pinus sylvestris bark", "Scots pine Scotland", "Pinus sylvestris needles cone"],
        ["Needles in twisted pairs, 4-7 cm", "Upper bark thin, papery and orange-red"],
        ["Old trees flat-topped with bare boles", "Blue-grey foliage in tufts at branch ends"]),
    "l6_betula_pendula": ("Betula pendula", ["Betula pendula bark", "silver birch autumn Scotland", "silver birch winter twigs"],
        ["White bark with dark horizontal lines and black diamonds", "Twigs thin, hairless, with pale warts"],
        ["Hanging whip-like branchlets", "Bare crown reads as purple-brown haze", "White stems stay bright when wet"]),
    "l6_alnus_glutinosa": ("Alnus glutinosa", ["Alnus glutinosa leaves cones", "alder autumn"],
        ["Leaf racket-shaped with a notched tip", "Small woody cones and stalked purple buds"],
        ["Dark narrow crowns along water", "Leaves still green when birch is yellow"]),
    "l6_birch_snag_fomes": ("Fomes fomentarius", ["Fomes fomentarius birch Scotland", "hoof fungus birch", "dead birch snag"],
        ["Bracket hoof-shaped with concentric ridges, grey above", "Flat cream-brown pore surface beneath"],
        ["Brackets level regardless of trunk lean", "Birch bark persists as a white tube round rotten wood"]),
    "l6_larix_hybrid": ("Larix", ["larch autumn Scotland plantation", "Larix autumn needles", "Larix kaempferi autumn"],
        ["Soft needles in rosettes on short spurs", "Small upright cones"],
        ["Straw-gold belts among dark spruce in autumn", "Open crown with hanging branchlets"]),
}

# Names other databases file the same plant under; tried in order after the main name.
SYNONYMS = {
    "l3_blechnum_spicant": ["Struthiopteris spicant"],
    "l2_deschampsia_flexuosa": ["Avenella flexuosa"],
    "l1_racomitrium_aciculare": ["Codriophorus acicularis"],
    "l1_polytrichastrum_formosum": ["Polytrichum formosum"],
    "l2_chamaenerion_angustifolium": ["Epilobium angustifolium"],
    "l6_larix_hybrid": ["Larix kaempferi", "Larix decidua"],
}

REJECT_IF = [
    "direct sun with hard shadows (keep only for the sun-break set)",
    "on-camera flash (keep only for the point-light set)",
    "herbarium sheet or scan, when the slot asks for a living plant",
    "cultivar, garden or pot-grown specimen",
    "long edge under 1600 px",
    "watermark, caption or scale card covering the subject",
    "taken outside September to November, for species whose look changes by season",
    "identification not research-grade (iNaturalist) or without a determiner (GBIF)",
]


def _existing_sets():
    """Photo sets already downloaded by fetch_real_references.py, keyed by taxon."""
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "references" / "manifest.json"
    out = {}
    if p.exists():
        for sid, s in json.loads(p.read_text()).get("subjects", {}).items():
            n = len(s.get("photos", []))
            if n:
                out.setdefault(s.get("taxon"), []).append({"dir": f"references/{sid}/", "photos": n})
    return out


EXISTING = _existing_sets()


def build(entry):
    taxon, queries, macro, field = REFS[entry["id"]]
    names = ([taxon] if taxon else []) + SYNONYMS.get(entry["id"], [])
    seasonal = entry["anatomical_spec"].get("dead_senescent_ratio", 0) not in (0, 0.0, 1.0)
    out = {
        "download_dir": f"references/{entry['id']}/",
        "already_downloaded": [s for n in names for s in EXISTING.get(n, [])],
        "taxon_names": names,
        "target_count": {"macro": 8, "field_wet_overcast": 12},
        "wikimedia_commons": {
            "category": f"Category:{taxon}" if taxon else None,
            "search_queries": ([f"{taxon} wet", f"{taxon} rain"] if taxon else []) + queries,
            "query_note": "Commons matches every word, so the downloader shortens a query from the right, never below two words, until it finds enough photos. Checked 2026-11-30: 'spruce needle litter forest floor' finds nothing, 'needle litter' finds 42.",
            "api": "https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search&gsrnamespace=6"
                   "&gsrlimit=50&gsrsearch={query}&prop=imageinfo&iiprop=url|size|extmetadata&iiurlwidth=2400",
        },
        "gbif": None,
        "inaturalist": None,
        "anatomy_checkpoints_macro": macro,
        "anatomy_checkpoints_field_wet_overcast": field,
        "reject_if": REJECT_IF,
    }
    if taxon:
        out["gbif"] = {
            "resolve": "https://api.gbif.org/v1/species/match?name=" + taxon.replace(" ", "%20"),
            "occurrence_search": "https://api.gbif.org/v1/occurrence/search?taxonKey={usageKey}&mediaType=StillImage"
                                 "&country=GB&decimalLatitude=54.6,57.0&decimalLongitude=-6.5,-3.5&limit=100"
                                 + ("&month=9,11" if seasonal else ""),
            "licenses": LICENSES_GBIF,
        }
        params = {"taxon_name": taxon, "quality_grade": "research", "photos": "true",
                  "photo_license": LICENSES_INAT, "per_page": 60, "order_by": "votes", **BBOX}
        if seasonal:
            params["month"] = ",".join(str(m) for m in MONTHS)
        out["inaturalist"] = {
            "endpoint": "https://api.inaturalist.org/v1/observations",
            "params": params,
            "synonyms": SYNONYMS.get(entry["id"], []),
            "fallback": "if fewer than 12 usable photos, widen the box to all of Britain and Ireland (swlat 49.8, swlng -10.7, nelat 60.9, nelng 1.8)",
            "photo_size": "replace 'square' with 'original' in each photo url",
        }
    return out
