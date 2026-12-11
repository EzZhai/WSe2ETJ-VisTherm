"""Create SWIR fire masks and PCA-assisted candidate smoke regions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from config import FIRE_SWIR_THRESHOLD, RANDOM_SEED, as_hwc, load_vector, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reflectance_cube", type=Path)
    parser.add_argument("wavelengths", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--smoke-clusters", type=int, nargs="*", default=[])
    parser.add_argument("--manual-smoke-mask", type=Path)
    parser.add_argument("--fire-threshold", type=float, default=FIRE_SWIR_THRESHOLD)
    parser.add_argument("--pca-sample-size", type=int, default=810_000)
    parser.add_argument("--clusters", type=int, default=6)
    return parser.parse_args()


def save_cluster_overlays(
    labels: np.ndarray, rgb: np.ndarray, output_dir: Path, clusters: int
) -> None:
    scale = np.nanpercentile(rgb, 99.5)
    base = np.clip(rgb / max(scale, 1e-12), 0, 1)
    for cluster in range(clusters):
        overlay = base.copy()
        overlay[labels == cluster] = (1.0, 0.0, 0.0)
        plt.imsave(output_dir / f"pca_cluster_{cluster:02d}.png", overlay)


def main() -> None:
    args = parse_args()
    wavelengths = load_vector(args.wavelengths)
    cube = as_hwc(np.load(args.reflectance_cube), wavelengths.size).astype(np.float32)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    swir = wavelengths > 2000.0
    if not swir.any():
        raise ValueError("No wavelengths above 2000 nm were found.")
    intensity = np.nansum(cube[..., swir], axis=-1)
    fire = np.isfinite(intensity) & (intensity > args.fire_threshold)

    visible = (wavelengths >= 400.0) & (wavelengths <= 500.0)
    features = cube[..., visible].reshape(-1, visible.sum())
    valid = np.isfinite(features).all(axis=1)
    rng = np.random.default_rng(RANDOM_SEED)
    fit_rows = np.flatnonzero(valid)
    if fit_rows.size > args.pca_sample_size:
        fit_rows = rng.choice(fit_rows, args.pca_sample_size, replace=False)
    pca = PCA(n_components=min(3, visible.sum()), random_state=RANDOM_SEED)
    sample_scores = pca.fit_transform(features[fit_rows])
    clustering = KMeans(
        n_clusters=args.clusters, n_init=10, random_state=RANDOM_SEED
    ).fit(sample_scores)
    flat_labels = np.full(features.shape[0], -1, dtype=np.int16)
    flat_labels[valid] = clustering.predict(pca.transform(features[valid]))
    labels = flat_labels.reshape(cube.shape[:2])

    if args.manual_smoke_mask:
        smoke = np.asarray(np.load(args.manual_smoke_mask), dtype=bool)
    else:
        smoke = np.isin(labels, args.smoke_clusters)
    if smoke.shape != fire.shape:
        raise ValueError(
            "Smoke mask and reflectance cube have different spatial shapes."
        )
    smoke &= ~fire

    np.save(
        args.output_dir / "overall_intensity_gt2000nm.npy", intensity.astype(np.float32)
    )
    np.save(args.output_dir / "fire_mask.npy", fire)
    np.save(args.output_dir / f"pca_labels_k{args.clusters}.npy", labels)
    np.save(args.output_dir / "smoke_mask.npy", smoke)
    rgb = (
        np.load(args.rgb)
        if args.rgb
        else cube[..., [np.argmin(abs(wavelengths - x)) for x in (665, 560, 490)]]
    )
    save_cluster_overlays(labels, rgb, args.output_dir, args.clusters)
    save_json(
        args.output_dir / "fire_smoke_metadata.json",
        {
            "fire_rule": "sum(apparent reflectance bands above 2000 nm) > threshold",
            "fire_threshold": args.fire_threshold,
            "pca_wavelength_range_nm": [400.0, 500.0],
            "pca_components": int(pca.n_components_),
            "pca_clusters": args.clusters,
            "smoke_cluster_ids": args.smoke_clusters,
            "smoke_manual_review_required": args.manual_smoke_mask is None,
            "fire_overrides_smoke": True,
        },
    )


if __name__ == "__main__":
    main()
