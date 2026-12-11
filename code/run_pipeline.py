"""Run the core model from aligned prepared scenes, with paths supplied at runtime."""

import argparse, importlib, os
from pathlib import Path
import numpy as np
import pandas as pd
from config import as_hwc, save_json, CHANNEL_COUNTS
from model_io import PACKAGE, load_scene_manifest, normalize_cube


def prepare_features(
    manifest, ancillary, response, output, workers=1, thermal_cache=None
):
    table = load_scene_manifest(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with np.load(ancillary) as z:
        anc = {k: z[k] for k in z.files}
    with np.load(response) as z:
        stack = {k: z[k] for k in z.files}
    if stack["response"].shape[1] != 196:
        raise ValueError("The full model requires 196 measured channels")
    thermal = importlib.import_module("08_thermal_model")
    forward = importlib.import_module("09_simulate_etj_channels")
    pre = importlib.import_module("04_preprocess_enmap")
    rows = []
    for item in table.itertuples(index=False):
        home = output / "scenes" / item.scene_id
        home.mkdir(parents=True, exist_ok=True)
        if thermal_cache is None:
            thermal.run(
                np.load(item.reflectance_path, mmap_mode="r"),
                anc,
                90 - pre.sun_zenith_degrees(item.metadata_path),
                home / "thermal",
                workers,
            )
            delta = np.load(home / "thermal/delta_temperature_K.npy")
        else:
            delta = np.load(
                Path(thermal_cache) / item.scene_id / "delta_temperature_K.npy"
            )
        toa_native = np.load(item.toa_path, mmap_mode="r")
        toa = as_hwc(toa_native, len(anc["wavelength_nm"]))
        record = dict(
            scene_id=item.scene_id, label_path=os.path.relpath(item.label_path, output)
        )
        for base in [100, 200, 300]:
            name = f"ETJ_{base}K"
            folder = home / name
            forward.run(toa, anc["wavelength_nm"], delta, stack, base, folder)
            record[name + "_path"] = os.path.relpath(folder / "features.npy", output)
        n = 78
        for name, start, stop in [
            ("VNIR", 0, n),
            ("SWIR", n, len(anc["wavelength_nm"])),
            ("TOA", 0, len(anc["wavelength_nm"])),
        ]:
            folder = home / name
            native = (
                toa_native[start:stop]
                if toa_native.shape[0] == len(anc["wavelength_nm"])
                else toa_native[..., start:stop]
            )
            normalize_cube(
                toa[..., start:stop], folder / "features.npy", scale_source=native
            )
            record[name + "_path"] = os.path.relpath(folder / "features.npy", output)
        rgb = np.load(item.rgb_path, mmap_mode="r")
        normalize_cube(rgb, home / "RGB/features.npy")
        record["RGB_path"] = os.path.relpath(home / "RGB/features.npy", output)
        rows.append(record)
        pd.DataFrame(rows).to_csv(output / "feature_manifest.csv", index=False)
    save_json(
        output / "feature_metadata.json",
        dict(
            candidate_channels=196,
            branch_scales=[1, 1],
            bases_K=[100, 200, 300],
            wavelength_nm=anc["wavelength_nm"].tolist(),
            thermal_cache_used=thermal_cache is not None,
            normalization="one scene-wide abs p99.9 over each representation; no clipping",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("features")
    q.add_argument("scene_manifest", type=Path)
    q.add_argument("ancillary", type=Path)
    q.add_argument("response_archive", type=Path)
    q.add_argument("output_dir", type=Path)
    q.add_argument("--workers", type=int, default=1)
    q.add_argument(
        "--thermal-cache",
        type=Path,
        help="Optional previously computed label-independent thermal maps with the same optical/Rth assumptions",
    )
    q = sub.add_parser("dataset")
    q.add_argument("feature_manifest", type=Path)
    q.add_argument("output_dir", type=Path)
    q.add_argument("--resample", action="store_true")
    q = sub.add_parser("train")
    q.add_argument("dataset", type=Path)
    q.add_argument("results", type=Path)
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--counts", nargs="+", type=int)
    q = sub.add_parser("infer")
    q.add_argument("feature_manifest", type=Path)
    q.add_argument("results", type=Path)
    q.add_argument("--channels", type=int, default=10)
    q.add_argument(
        "--all-counts",
        action="store_true",
        help="Infer every trained channel-count model for test curves",
    )
    a = p.parse_args()
    techs = ["VNIR", "RGB", "TOA", "SWIR", "ETJ_100K", "ETJ_200K", "ETJ_300K"]
    if a.command == "features":
        prepare_features(
            a.scene_manifest,
            a.ancillary,
            a.response_archive,
            a.output_dir,
            a.workers,
            a.thermal_cache,
        )
    elif a.command == "dataset":
        importlib.import_module("10_build_ml_dataset").build(
            a.feature_manifest, a.output_dir, techs, a.resample
        )
    elif a.command == "train":
        trainer = importlib.import_module("11_train_and_evaluate")
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            for tech in techs:
                counts = (
                    [1, 2, 3]
                    if tech == "RGB"
                    else [
                        k
                        for k in (a.counts or CHANNEL_COUNTS)
                        if k <= ({"VNIR": 75, "SWIR": 100, "TOA": 192}.get(tech, 196))
                    ]
                )
                if tech == "VNIR":
                    counts = sorted({min(k, 75) for k in (a.counts or CHANNEL_COUNTS)})
                if counts:
                    trainer.train(a.dataset, a.results, tech, counts, a.workers)
    else:
        trainer = importlib.import_module("11_train_and_evaluate")
        for tech in techs:
            k = 3 if tech == "RGB" else a.channels
            folders = (
                sorted((a.results / tech).glob("channels_*"))
                if a.all_counts
                else [a.results / tech / f"channels_{k:03d}"]
            )
            for folder in folders:
                trainer.infer(
                    folder / "model.npz",
                    a.feature_manifest,
                    tech,
                    folder / "test_predictions",
                )


if __name__ == "__main__":
    main()
