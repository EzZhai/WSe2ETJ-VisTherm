"""Download EnMAP L2A assets listed in the selected-scene catalog."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

from config import ensure_dir

STAC_ITEM_URL = "https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/ENMAP_HSI_L2A/items/{item_id}"
ASSET_TERMS = ("spectral", "metadata", "vnir", "quicklook")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--asset-terms", nargs="+", default=list(ASSET_TERMS))
    return parser.parse_args()


def selected_assets(item: dict, terms: list[str]) -> list[tuple[str, dict]]:
    selected = []
    for key, asset in item.get("assets", {}).items():
        description = " ".join(
            [key, str(asset.get("title", "")), str(asset.get("description", ""))]
        ).lower()
        if any(term.lower() in description for term in terms):
            selected.append((key, asset))
    return selected


def download(url: str, target: Path, session: requests.Session) -> None:
    if target.exists() and target.stat().st_size:
        return
    partial = target.with_suffix(target.suffix + ".part")
    headers = {"Range": f"bytes={partial.stat().st_size}-"} if partial.exists() else {}
    with session.get(url, headers=headers, stream=True, timeout=120) as response:
        response.raise_for_status()
        mode = "ab" if response.status_code == 206 and partial.exists() else "wb"
        with partial.open(mode) as stream:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    stream.write(chunk)
    partial.replace(target)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    catalog = pd.read_csv(args.catalog)
    if "enmap_item_id" not in catalog:
        raise ValueError("Catalog must contain an 'enmap_item_id' column.")
    manifest: list[dict] = []
    auth = None
    if os.getenv("ENMAP_USERNAME") and os.getenv("ENMAP_PASSWORD"):
        auth = (os.environ["ENMAP_USERNAME"], os.environ["ENMAP_PASSWORD"])
    with requests.Session() as session:
        session.auth = auth
        for item_id in catalog.enmap_item_id.drop_duplicates():
            response = session.get(STAC_ITEM_URL.format(item_id=item_id), timeout=60)
            response.raise_for_status()
            item = response.json()
            scene_dir = ensure_dir(args.output_dir / item_id)
            assets = selected_assets(item, args.asset_terms)
            if not assets:
                logging.warning("No requested assets found for %s", item_id)
            for key, asset in assets:
                url = asset["href"]
                name = Path(urlparse(url).path).name or key
                target = scene_dir / name
                download(url, target, session)
                manifest.append(
                    {
                        "enmap_item_id": item_id,
                        "asset_key": key,
                        "path": str(target),
                        "bytes": target.stat().st_size,
                    }
                )
                logging.info("Downloaded %s / %s", item_id, name)
    pd.DataFrame(manifest).to_csv(
        args.output_dir / "download_manifest.csv", index=False
    )


if __name__ == "__main__":
    main()
