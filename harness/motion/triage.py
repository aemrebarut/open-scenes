"""Diversity checks, Stage-0 route-stretch triage, and two-axis human preference promotion gate."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np


def route_arc_length(route_pts) -> float:
    pts = np.asarray(route_pts, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def check_diversity(spec: dict, scene_name: str = "") -> dict:
    """Audit a motion recipe for paradigm diversity, source variety, and route-stretch risk."""
    candidates = spec.get("candidates", {})
    modes: dict[str, list[str]] = {}
    takes: dict[str, list[str]] = {}
    warnings: list[str] = []
    rows = []

    route_m = route_arc_length(spec.get("route", []))
    for cid, cfg in candidates.items():
        mode = cfg.get("mode", "unknown")
        take = cfg.get("take") or cfg.get("source") or "(optical guide)"
        mood = cfg.get("mood") or cfg.get("intent") or ""
        modes.setdefault(mode, []).append(cid)
        takes.setdefault(take, []).append(cid)

        src_travel = cfg.get("source_travel_m")
        stretch = (route_m / float(src_travel)) if (src_travel and float(src_travel) > 0.1 and route_m > 0.1) else None
        if mode == "native" and stretch is not None and stretch > 1.4:
            warnings.append(
                f"{cid}: native full-body stretch {stretch:.2f}x ({src_travel:.2f}m -> {route_m:.2f}m); "
                f"high risk of deep knee crouch — include a 'layered' hybrid candidate over an optical base for comparison."
            )
        rows.append(
            dict(
                id=cid,
                label=cfg.get("label", cid),
                mode=mode,
                take=take,
                mood=mood,
                stretch=round(stretch, 2) if stretch is not None else None,
            )
        )

    if len(candidates) >= 2 and len(modes) < 2:
        warnings.append(
            f"Low paradigm diversity: all {len(candidates)} candidates use mode={next(iter(modes))!r}. "
            f"Include at least 2 distinct modes (e.g., optical + layered + native) before blind human judging."
        )
    if len(candidates) >= 2 and len(takes) < 2:
        warnings.append(
            f"Low source diversity: all candidates share one take ({next(iter(takes))!r}). "
            f"Include at least 2 distinct performances/videos to give human reviewers meaningful contrast."
        )

    return {
        "scene": scene_name,
        "route_m": round(route_m, 3),
        "n_candidates": len(candidates),
        "modes": {k: len(v) for k, v in modes.items()},
        "unique_modes": len(modes),
        "unique_takes": len(takes),
        "diverse": (len(modes) >= 2 or len(candidates) < 2),
        "warnings": warnings,
        "candidates": rows,
    }


def _tally_axis(votes: list[dict], axis: str) -> dict[str, dict]:
    stats: dict[str, dict] = {}

    def ensure(aid: str) -> dict:
        return stats.setdefault(aid, {"id": aid, "wins": 0, "draws": 0, "losses": 0, "comparisons": 0})

    for v in votes:
        v_axis = v.get("axis", "natural")
        if v_axis != axis:
            continue
        a, b, w = v.get("a"), v.get("b"), v.get("winner")
        if not a or not b or not w:
            continue
        sa, sb = ensure(a), ensure(b)
        sa["comparisons"] += 1
        sb["comparisons"] += 1
        if w == "tie":
            sa["draws"] += 1
            sb["draws"] += 1
        elif w == a:
            sa["wins"] += 1
            sb["losses"] += 1
        elif w == b:
            sb["wins"] += 1
            sa["losses"] += 1
    return stats


def summarize_human_votes(votes_path: Path, scene_name: str = "", min_votes: int = 3) -> dict:
    """Summarize persistent two-axis (naturalness + scene fit) blind human votes."""
    gallery_url = f"http://127.0.0.1:8731/scenes/{scene_name}/motion/review/index.html" if scene_name else "motion/review/index.html"
    if not votes_path.exists():
        return {
            "ready": False,
            "vote_count": 0,
            "reason": f"No human votes recorded yet. Open {gallery_url} and judge at least {min_votes} blind pairs before promoting.",
            "gallery_url": gallery_url,
            "ranking": [],
        }
    raw = json.loads(votes_path.read_text())
    votes = raw.get("votes", [])
    if len(votes) < min_votes:
        return {
            "ready": False,
            "vote_count": len(votes),
            "reason": f"Only {len(votes)}/{min_votes} human votes recorded. Open {gallery_url} and complete blind judging before promoting.",
            "gallery_url": gallery_url,
            "ranking": [],
        }

    nat = _tally_axis(votes, "natural")
    fit = _tally_axis(votes, "fit")
    all_ids = sorted(set(nat) | set(fit))
    ranking = []
    for aid in all_ids:
        n = nat.get(aid, {"wins": 0, "draws": 0, "losses": 0, "comparisons": 0})
        f = fit.get(aid, {"wins": 0, "draws": 0, "losses": 0, "comparisons": 0})
        n_rate = (n["wins"] + 0.5 * n["draws"]) / n["comparisons"] if n["comparisons"] else None
        f_rate = (f["wins"] + 0.5 * f["draws"]) / f["comparisons"] if f["comparisons"] else None
        # Combined score favors candidates that win on BOTH naturalness and scene fit when both axes are rated
        if n_rate is not None and f_rate is not None:
            combined = 0.55 * n_rate + 0.45 * f_rate
        else:
            combined = n_rate if n_rate is not None else (f_rate if f_rate is not None else 0.0)
        ranking.append(
            {
                "id": aid,
                "natural_rate": round(n_rate, 4) if n_rate is not None else None,
                "natural_record": f"{n['wins']}W/{n['draws']}T/{n['losses']}L",
                "natural_n": n["comparisons"],
                "fit_rate": round(f_rate, 4) if f_rate is not None else None,
                "fit_record": f"{f['wins']}W/{f['draws']}T/{f['losses']}L",
                "fit_n": f["comparisons"],
                "combined_score": round(combined, 4),
            }
        )
    ranking.sort(key=lambda r: (r["combined_score"], r["natural_rate"] or -1.0, r["natural_n"]), reverse=True)
    return {
        "ready": True,
        "vote_count": len(votes),
        "has_fit_axis": any(r["fit_n"] > 0 for r in ranking),
        "gallery_url": gallery_url,
        "notes": raw.get("notes", []),
        "ranking": ranking,
    }


def promote_from_votes(
    scene: Path,
    spec: dict,
    review_dir: Path,
    keep: list[str] | None = None,
    top_k: int = 2,
    min_votes: int = 3,
    dry_run: bool = False,
) -> dict:
    """Enforce the human preference gate and prune unchosen workflow candidates while preserving baselines."""
    votes_path = review_dir / "human_votes.json"
    summary = summarize_human_votes(votes_path, scene_name=scene.name, min_votes=min_votes)
    if not summary["ready"] and not keep:
        raise RuntimeError(summary["reason"])

    protected = set([spec["guide"], *spec.get("baselines", [])])
    workflow_ids = set(spec.get("candidates", {}).keys())

    if keep:
        chosen = set(keep)
    else:
        ranked_wf = [r["id"] for r in summary["ranking"] if r["id"] in workflow_ids]
        chosen = set(ranked_wf[: max(1, top_k)])

    bundle_path = scene / "bundle/bundle.json"
    bundle = json.loads(bundle_path.read_text())
    installed_wf = [
        aid
        for aid, ev in bundle["events"].items()
        if aid in workflow_ids and aid not in protected and ev.get("motion_workflow") == 1
    ]
    to_drop = [aid for aid in installed_wf if aid not in chosen]
    to_keep = sorted((protected & set(bundle["events"])) | (chosen & set(bundle["events"])))

    if not dry_run and to_drop:
        for aid in to_drop:
            del bundle["events"][aid]
            bin_p = scene / "bundle" / f"actor_{aid}.bin"
            if bin_p.exists():
                bin_p.unlink()
            act_d = scene / "actors" / aid
            if act_d.exists():
                shutil.rmtree(act_d)
        bundle_path.write_text(json.dumps(bundle, indent=2) + "\n")

    return {
        "dry_run": dry_run,
        "protected_baselines": sorted(protected),
        "kept_events": to_keep,
        "pruned_events": to_drop,
        "human_summary": summary,
    }
