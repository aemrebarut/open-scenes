"""Fetch native retargets from existing Cartwheel captures without creating jobs."""

import json
import os
import tempfile
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch(spec, assets):
    token = os.environ["CARTWHEEL_API_KEY"]
    api = build_opener(NoRedirect)
    assets.mkdir(exist_ok=True, parents=True)
    for take in spec["takes"].values():
        dest = assets / take["file"]
        if dest.exists():
            continue
        query = urlencode(
            dict(characterID=spec["character"], downloadType="gltf", fps=spec["fps"])
        )
        request = Request(
            "https://external-mogen.api.getcartwheel.com/motion/"
            + quote(take["motion"], safe="")
            + "?"
            + query,
            headers={"x-api-key": token, "Accept": "application/json"},
        )
        try:
            with api.open(request, timeout=180) as response:
                result = json.load(response)
        except HTTPError as err:
            raise RuntimeError(
                f"Cartwheel returned HTTP {err.code} for {take['motion']}"
            ) from None
        url = result.get("gltfURL", "")
        host = urlsplit(url)
        if host.scheme != "https" or host.hostname not in {
            "cartwheel-mogen-resources.s3.amazonaws.com",
            "cartwheel-mogen-resources.s3.us-east-1.amazonaws.com",
        }:
            raise ValueError("Cartwheel did not return a production GLB asset")
        try:
            with api.open(url, timeout=180) as response:
                blob = response.read()
        except HTTPError as err:
            raise RuntimeError(
                f"Cartwheel asset download returned HTTP {err.code}"
            ) from None
        if blob[:4] != b"glTF" or len(blob) != int.from_bytes(blob[8:12], "little"):
            raise ValueError("Incomplete native GLB")
        with tempfile.NamedTemporaryFile(dir=assets, delete=False) as tmp:
            tmp.write(blob)
        os.replace(tmp.name, dest)
        print(dest)
