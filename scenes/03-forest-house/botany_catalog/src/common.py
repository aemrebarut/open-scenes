"""Shared helpers for the Scene 03 botanical catalog generator.

Every number in the physics block that can be derived is derived here from the
stated inputs, so the catalog never carries a hand-typed frequency.
"""
import math

LAYERS = {
    0: "Ground substrate, litter and deadwood",
    1: "Bryophytes, lichens and biofilms",
    2: "Graminoids, rushes and forest-floor herbs",
    3: "Ferns and bracken",
    4: "Dwarf shrubs, bramble and climbers",
    5: "Understory saplings and regenerating edge",
    6: "Mature canopy trees and snags",
}

REPRESENTATIONS = (
    "pure_highpoly_mesh",
    "hybrid_mesh_gspl",
    "relightable_gspl",
    "scanned_mesh_marso_pbr",
)

# Appended to every specimen prompt so reference images are shot the same way.
PROMPT_SUFFIX = (
    " Single specimen isolated on a seamless neutral 18% grey backdrop, cross-polarised "
    "diffuse studio strobes (no specular hotspots, no cast shadow, no baked lighting), "
    "100 mm macro lens at f/11, focus-stacked edge to edge, colour-checker calibrated, "
    "millimetre scale bar at the lower edge, botanical herbarium plate, real photograph, "
    "no labels, no text, no hands."
)

ENTRIES = []


def O(dry, wet, rf, rb, coat_w, sss_mm, sss_tint, **extra):
    """optical_pbr_spec. Albedo is linear Rec.709. Roughness front = upper/adaxial
    or outer face, back = lower/abaxial or inner face."""
    d = {
        "albedo_dry_linear": dry,
        "albedo_wet_linear": wet,
        "roughness_front": rf,
        "roughness_back": rb,
        "clearcoat_ior_wet_film": 1.333,
        "clearcoat_weight_wet": coat_w,
        "sss_thickness_mm": sss_mm,
        "sss_transmission_tint_linear": sss_tint,
    }
    d.update(extra)
    return d


def _f1(E_GPa, d_mm, tip_mm, L_m, rho, load):
    """First bending mode of a tapered cantilever, Euler-Bernoulli.
    Coefficient runs from 3.516 (uniform rod) to 8.72 (full cone); foliage mass
    is treated as extra distributed mass (load = foliage mass / rod mass)."""
    d = d_mm * 1e-3
    t = max(0.0, min(1.0, tip_mm / d_mm))
    c = 3.516 + (8.72 - 3.516) * (1.0 - t)
    base = c / (2 * math.pi) * math.sqrt(E_GPa * 1e9 * d * d / (16.0 * rho)) / (L_m * L_m)
    return base / math.sqrt(1.0 + load)


def R(E_GPa, d_mm, tip_mm, L_m, load, zeta, ret_mg, basis, rho=900, wet=0.25, organ="", **extra):
    """physics_spec for a flexible organ modelled as a Cosserat rod."""
    dry = _f1(E_GPa, d_mm, tip_mm, L_m, rho, load)
    d = {
        "model": "cosserat_rod_tapered_cantilever",
        "rod_organ": organ,
        "E_GPa": E_GPa,
        "rod_diameter_mm": d_mm,
        "rod_tip_diameter_mm": tip_mm,
        "rod_length_m": L_m,
        "tissue_density_kg_m3": rho,
        "foliage_load_ratio": load,
        "wet_mass_fraction": wet,
        "fundamental_hz": round(dry, 2),
        "fundamental_hz_wet": round(dry / math.sqrt(1.0 + wet), 2),
        "fundamental_hz_basis": "analytic_beam_prior",
        "damping_ratio": zeta,
        "raindrop_retention_mg": ret_mg,
        "raindrop_retention_basis": basis,
    }
    d.update(extra)
    return d


def TREE(dbh_cm, H_m, E_GPa, zeta, ret_mg, basis, **extra):
    """physics_spec for a whole tree. Frequency from the pooled conifer regression
    f = 0.0766 + 3.1219 * DBH[cm] / H[m]^2 (recalled from Moore & Maguire 2004;
    coefficients to be checked against the paper before they are quoted)."""
    f = 0.0766 + 3.1219 * dbh_cm / (H_m * H_m)
    d = {
        "model": "whole_tree_sway_regression",
        "rod_organ": "main stem",
        "E_GPa": E_GPa,
        "rod_diameter_mm": dbh_cm * 10.0,
        "rod_length_m": H_m,
        "fundamental_hz": round(f, 2),
        "fundamental_hz_wet": round(f * 0.94, 2),
        "fundamental_hz_basis": "tree_sway_regression_prior",
        "damping_ratio": zeta,
        "raindrop_retention_mg": ret_mg,
        "raindrop_retention_basis": basis,
    }
    d.update(extra)
    return d


def RIGID(E_GPa, ret_mg, basis, **extra):
    """physics_spec for a substrate or crust that does not sway."""
    d = {
        "model": "rigid_or_granular_no_sway",
        "rod_organ": None,
        "E_GPa": E_GPa,
        "rod_diameter_mm": None,
        "fundamental_hz": None,
        "fundamental_hz_wet": None,
        "fundamental_hz_basis": "not_applicable",
        "damping_ratio": None,
        "raindrop_retention_mg": ret_mg,
        "raindrop_retention_basis": basis,
    }
    d.update(extra)
    return d


def E(id, layer, common, latin, status, h, ell, habitat, anat, opt, phys, rep, why, prompt,
      req=True, plate="inferred", conf="medium", early=None, late=None):
    """Register one catalog entry.

    ell   = (L, F, R, N)
    conf  = how sure the Ellenberg numbers are as recalled: high | medium | low
    plate = visible | probable | inferred  (is it identifiable in plate_hi.jpg)
    early / late = dead or senescent organ fraction in early autumn (the brief)
                   and in the state the locked plate actually shows
    """
    assert rep in REPRESENTATIONS, (id, rep)
    assert layer in LAYERS, id
    anat = dict(anat)
    if early is not None:
        anat["dead_senescent_ratio"] = early
        anat["dead_senescent_ratio_plate_match"] = late if late is not None else early
    if layer == 0:
        src = "site condition of the micro-site, not a species value"
    elif status.startswith("lichen") or status.startswith("alga"):
        src = "Wirth lichen indicator values, same 1-9 scales, recalled"
    elif layer == 1:
        src = "BRYOATT (Hill et al. 2007), recalled"
    else:
        src = "PLANTATT (Hill et al. 2004), recalled"
    ENTRIES.append({
        "id": id,
        "layer": layer,
        "layer_name": LAYERS[layer],
        "common_name": common,
        "latin_name": latin,
        "status_in_northern_britain": status,
        "listed_in_brief": req,
        "plate_evidence": plate,
        "height_range_m": list(h),
        "ellenberg": {"L": ell[0], "F": ell[1], "R": ell[2], "N": ell[3],
                      "source": src, "confidence": conf},
        "micro_habitat_in_scene03": habitat,
        "anatomical_spec": anat,
        "optical_pbr_spec": opt,
        "physics_spec": phys,
        "recommended_representation": rep,
        "representation_rationale": why,
        "studio_prompt": prompt.strip() + PROMPT_SUFFIX,
    })
