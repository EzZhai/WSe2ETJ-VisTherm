"""Build portable ancillary/response archives or a manifest of prepared scenes."""

import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
from config import RESPONSE_TEMPERATURES_K, save_json
from model_io import PACKAGE, read_json, sha256


def ancillary(args):
    from thermal_fit import load_astmg173_global_tilt

    wl = np.load(args.supporting_dir / "wavelengths_common.npy")
    solar = pd.read_excel(args.supporting_dir / "astmg173.xls", header=1)
    x = pd.to_numeric(solar.iloc[:, 0], errors="coerce").to_numpy(float)
    direct = pd.to_numeric(solar.iloc[:, -1], errors="coerce").to_numpy(float)
    good = np.isfinite(x) & np.isfinite(direct)
    x = x[good]
    direct = direct[good]
    gw, global_tilt = load_astmg173_global_tilt(
        str(args.supporting_dir / "astmg173.xls")
    )
    atmosphere = pd.read_excel(args.supporting_dir / "atmospheric transmission.xlsx")
    aw = atmosphere.iloc[:, 0].to_numpy(float)
    av = atmosphere.iloc[:, 1].to_numpy(float)
    good = np.isfinite(aw) & np.isfinite(av)
    order = np.argsort(aw[good])
    aw = aw[good][order]
    av = np.clip(av[good][order], 0, 1)
    thermal_wl = np.linspace(2.0, 14.0, 512)
    arrays = dict(
        solar_archived_W_m2_nm=np.load(args.supporting_dir / "astm_interp_192.npy"),
        wavelength_nm=wl,
        solar_direct_W_m2_nm=np.interp(wl, x, direct),
        solar_global_tilt_W_m2_nm=np.interp(wl, gw, global_tilt),
        transmission=np.load(args.supporting_dir / "trans_interp_192.npy"),
        thermal_wavelength_um=thermal_wl,
        thermal_transmission=np.interp(thermal_wl, aw, av),
        smoke_reference=np.load(args.supporting_dir / "rho_smoke_192.npy"),
        vegetation_reference=np.load(args.supporting_dir / "rho_veg_192.npy"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    save_json(
        args.output.with_suffix(".json"),
        dict(
            inputs={
                p.name: sha256(p)
                for p in args.supporting_dir.iterdir()
                if p.name
                in [
                    "astm_interp_192.npy",
                    "astmg173.xls",
                    "atmospheric transmission.xlsx",
                    "wavelengths_common.npy",
                    "trans_interp_192.npy",
                    "rho_smoke_192.npy",
                    "rho_veg_192.npy",
                ]
            },
            thermal_atmosphere="full tabulated spectrum interpolated to 2-14 um",
            thermal_fit_solar="ASTM global tilted",
            visible_solar_default="archived astm_interp_192.npy (ASTM global tilted in source metadata)",
            visible_solar_alternatives=["ASTM direct normal", "ASTM global tilted"],
        ),
    )


def response(args):
    from response_library import load_temperature_stack_merged_from_selected_temps

    cfg = [dict(name="at_VBGn4", scale=1.0), dict(name="at_VBGn0o5", scale=1.0)]
    data, wl, vtg, temps = load_temperature_stack_merged_from_selected_temps(
        str(args.response_root), cfg, list(RESPONSE_TEMPERATURES_K), n_points=98
    )
    if data.shape != (8, 196, 98):
        raise ValueError(f"Unexpected measured response shape: {data.shape}")
    dw = np.diff(wl)
    weights = np.r_[dw[0] / 2, (dw[:-1] + dw[1:]) / 2, dw[-1] / 2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        response=data,
        wavelength_nm=wl,
        temperature_K=temps,
        VTG=vtg,
        integration_weights=weights,
    )
    save_json(
        args.output.with_suffix(".json"),
        dict(
            temperatures_K=temps.tolist(),
            shape=list(data.shape),
            input_files={
                str(p.relative_to(args.response_root)).replace("\\", "/"): sha256(p)
                for cfg_item in cfg
                for p in sorted((args.response_root / cfg_item["name"]).glob("*.mat"))
            },
            gate_range_cropping=False,
            branch_scales=[1.0, 1.0],
            absolute_response=True,
            temperature_extrapolation=False,
        ),
    )


def manifest(args):
    split = read_json(PACKAGE / "metadata/split_manifest.json")
    rows = []
    for key in ["train_scene_ids", "validation_scene_ids", "test_scene_ids"]:
        for scene in split[key]:
            source = args.project_root / scene / "cleaned"
            rows.append(
                dict(
                    scene_id=scene,
                    reflectance_path=source / "enmap_bsq_interp_192_center900.npy",
                    toa_path=source / "enmap_toa_radiance_192.npy",
                    rgb_path=source / "rgb_center900.npy",
                    label_path=args.project_root
                    / "ETJ200K_V4_eventHoldout_fullVal_20261116/scenes"
                    / scene
                    / "gt_label_values.npy",
                    metadata_path=next(
                        (args.project_root / scene).rglob("*METADATA.XML")
                    ),
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for row in rows:
        for k, v in list(row.items()):
            if k.endswith("_path"):
                if not v.exists():
                    raise FileNotFoundError(v)
                row[k] = os.path.relpath(v, args.output.parent)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "ancillary",
        help="Build ancillary_spectra.npz from the existing supporting-data tables",
    )
    p.add_argument("supporting_dir", type=Path)
    p.add_argument("output", type=Path)
    p.set_defaults(func=ancillary)
    p = sub.add_parser(
        "response", help="Build the exact 8-temperature, 196-channel response archive"
    )
    p.add_argument("response_root", type=Path)
    p.add_argument("output", type=Path)
    p.set_defaults(func=response)
    p = sub.add_parser(
        "project-manifest",
        help="Reference already prepared scenes in an existing project checkout",
    )
    p.add_argument("project_root", type=Path)
    p.add_argument("output", type=Path)
    p.set_defaults(func=manifest)
    args = parser.parse_args()
    args.func(args)
