"""Select manuscript fire events and match same-day EnMAP L2A scenes."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import pandas as pd
import requests

from config import (
    FIRMS_CONFIDENCE_MIN,
    FIRMS_FRP_QUANTILE,
    FIRMS_START_DATE,
    SEARCH_RADIUS_KM,
    save_json,
)

STAC_SEARCH_URL = "https://geoservice.dlr.de/eoc/ogc/stac/v1/search"
CONUS_BOUNDS = (-125.0, 24.0, -66.0, 50.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("firms_csv", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence-min", type=float, default=FIRMS_CONFIDENCE_MIN)
    parser.add_argument("--frp-quantile", type=float, default=FIRMS_FRP_QUANTILE)
    parser.add_argument("--start-date", default=FIRMS_START_DATE)
    parser.add_argument("--radius-km", type=float, default=SEARCH_RADIUS_KM)
    parser.add_argument("--limit-events", type=int)
    return parser.parse_args()


def confidence_as_number(series: pd.Series) -> pd.Series:
    mapped = (
        series.astype(str)
        .str.lower()
        .map(
            {
                "h": 100.0,
                "high": 100.0,
                "n": 80.0,
                "nominal": 80.0,
                "l": 0.0,
                "low": 0.0,
            }
        )
    )
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.fillna(mapped).fillna(0.0)


def load_events(paths: list[Path], args: argparse.Namespace) -> pd.DataFrame:
    events = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    required = {"latitude", "longitude", "acq_date", "confidence", "frp"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"FIRMS tables are missing columns: {sorted(missing)}")
    events["acq_date"] = pd.to_datetime(events["acq_date"], utc=True)
    events["confidence_numeric"] = confidence_as_number(events["confidence"])
    west, south, east, north = CONUS_BOUNDS
    keep = (
        events["longitude"].between(west, east)
        & events["latitude"].between(south, north)
        & (events["acq_date"] >= pd.Timestamp(args.start_date, tz="UTC"))
        & (events["confidence_numeric"] >= args.confidence_min)
    )
    events = events.loc[keep].copy()
    threshold = events["frp"].quantile(args.frp_quantile)
    events = events.loc[events["frp"] >= threshold].sort_values("frp", ascending=False)
    return events.head(args.limit_events) if args.limit_events else events


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def scene_center(feature: dict) -> tuple[float, float]:
    bbox = feature["bbox"]
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def nearest_scene(
    event: pd.Series, radius_km: float, session: requests.Session
) -> dict | None:
    lat, lon = float(event.latitude), float(event.longitude)
    delta_lat = radius_km / 111.32
    delta_lon = radius_km / (111.32 * max(math.cos(math.radians(lat)), 0.1))
    day = event.acq_date.strftime("%Y-%m-%d")
    payload = {
        "collections": ["ENMAP_HSI_L2A"],
        "bbox": [lon - delta_lon, lat - delta_lat, lon + delta_lon, lat + delta_lat],
        "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z",
        "limit": 100,
    }
    response = session.post(STAC_SEARCH_URL, json=payload, timeout=60)
    response.raise_for_status()
    candidates = []
    for feature in response.json().get("features", []):
        center_lon, center_lat = scene_center(feature)
        distance = haversine_km(lon, lat, center_lon, center_lat)
        if distance <= radius_km:
            candidates.append((distance, feature))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    events = load_events(args.firms_csv, args)
    rows: list[dict] = []
    with requests.Session() as session:
        for index, event in events.iterrows():
            feature = nearest_scene(event, args.radius_km, session)
            if feature is None:
                continue
            center_lon, center_lat = scene_center(feature)
            rows.append(
                {
                    "enmap_item_id": feature["id"],
                    "enmap_datetime": feature["properties"].get("datetime"),
                    "enmap_center_lon": center_lon,
                    "enmap_center_lat": center_lat,
                    "enmap_bbox": ",".join(map(str, feature["bbox"])),
                    "fire_latitude": event.latitude,
                    "fire_longitude": event.longitude,
                    "fire_date": event.acq_date.date().isoformat(),
                    "fire_frp_mw": event.frp,
                    "fire_confidence": event.confidence_numeric,
                    "distance_km": haversine_km(
                        event.longitude, event.latitude, center_lon, center_lat
                    ),
                    "firms_row": int(index),
                }
            )
    catalog = pd.DataFrame(rows).sort_values(
        ["distance_km", "fire_frp_mw"], ascending=[True, False]
    )
    catalog = catalog.drop_duplicates("enmap_item_id", keep="first")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(args.output, index=False)
    save_json(
        args.output.with_suffix(".metadata.json"),
        {
            "firms_start_date": args.start_date,
            "confidence_min": args.confidence_min,
            "frp_quantile": args.frp_quantile,
            "search_radius_km": args.radius_km,
            "same_day_match": True,
            "selection_rule": "nearest EnMAP scene-footprint center",
            "input_event_count_after_filter": len(events),
            "matched_unique_scene_count": len(catalog),
        },
    )
    logging.info("Wrote %d matched scenes to %s", len(catalog), args.output)


if __name__ == "__main__":
    main()
