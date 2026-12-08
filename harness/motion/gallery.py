"""Produce a portable review page with synchronized, anonymous pairwise playback."""

import html
import json
from pathlib import Path


def inline_json(obj):
    return json.dumps(obj).replace("<", "\\u003c")


def build(out, scene, recipe, bundle):
    catalog = []
    links = {
        "Walk": "walk.mp4",
        "Source / render": "reference.mp4",
        "Side / front": "studio.mp4",
        "Trails": "trails.jpg",
        "Derivatives": "derivatives.png",
        "Stalls / reversals": "route.png",
        "Mesh audit": "mesh_check.json",
        "Protrusion / lift": "protrusion.png",
        "Motion gates": "mechanics.json",
        "Measurements": "evidence.json",
    }
    for actor in [*recipe.get("baselines", []), *recipe["candidates"]]:
        folder = out / actor
        if not (folder / "evidence.json").exists():
            continue
        if not actor or not all(
            c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for c in actor
        ):
            raise ValueError("Expected a simple event id")
        event = bundle["events"][actor]
        catalog.append(
            dict(
                id=actor,
                name=event["label"],
                duration=round(event["duration_s"], 2),
                baseline=actor not in recipe["candidates"],
                links={k: v for k, v in links.items() if (folder / v).exists()},
            )
        )
    if len(catalog) < 2:
        return
    template = Path(__file__).with_name("gallery.html").read_text()
    selection = out / "selection.json"
    data = json.loads(selection.read_text()) if selection.exists() else []
    (out / "index.html").write_text(
        template.replace("__CATALOG__", inline_json(catalog))
        .replace("__SELECTION__", inline_json(data))
        .replace("__SCENE__", html.escape(scene.name))
    )
