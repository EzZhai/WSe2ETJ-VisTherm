"""Evaluate a conditional Johnson-noise NEP/NETD reference independently of ML."""

import argparse
from pathlib import Path
import numpy as np
from config import save_json
from thermal_fit import integrate_exitance_over_wl_chunked


def calculate(
    KI,
    current_noise,
    absorptance,
    rth,
    temperature=1000.0,
    bandwidth=1.0,
    filling=1.0,
    wavelength_nm=None,
    transmission=None,
):
    if (
        min(abs(KI), current_noise, absorptance, rth, temperature, bandwidth, filling)
        <= 0
    ):
        raise ValueError(
            "Reference parameters must be positive (KI may have either sign)"
        )
    wl = np.linspace(2000, 14000, 512) if wavelength_nm is None else wavelength_nm
    if transmission is None:
        raise ValueError(
            "Supply an explicit thermal transmission spectrum or a named constant assumption"
        )
    delta = 0.01
    power = integrate_exitance_over_wl_chunked(
        wl, np.array([[temperature - delta, temperature + delta]]), transmission
    )
    derivative = float(
        (power[0, 1] - power[0, 0])
        / (2 * delta)
        * 900
        * filling
        * (0.25 / 2) ** 2
        / 653000.0**2
    )
    nep = current_noise / (absorptance * abs(KI) * rth)
    return dict(
        NEP_J_W_sqrtHz=nep,
        NETD_K=nep * np.sqrt(bandwidth) / derivative,
        collected_power_derivative_W_K=derivative,
        absorptance=absorptance,
        KI_A_K=KI,
        readout_assumption="Input KI and noise must refer to the stated visible illumination and operating point",
        scope="Independent reference projection; no noise injected into classification features",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--KI", type=float, required=True)
    p.add_argument("--current-noise", type=float, required=True)
    p.add_argument("--absorptance", type=float, required=True)
    p.add_argument("--rth", type=float, default=6250000.0)
    p.add_argument("--temperature", type=float, default=1000.0)
    p.add_argument("--bandwidth", type=float, default=1.0)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ancillary", type=Path)
    g.add_argument("--constant-transmission", type=float)
    a = p.parse_args()
    if a.ancillary:
        z = np.load(a.ancillary)
        wl = z["thermal_wavelength_um"] * 1000
        tau = z["thermal_transmission"]
    else:
        if not 0 <= a.constant_transmission <= 1:
            raise ValueError("Transmission must be in [0,1]")
        wl = np.linspace(2000, 14000, 512)
        tau = np.full(512, a.constant_transmission)
    result = calculate(
        a.KI,
        a.current_noise,
        a.absorptance,
        a.rth,
        a.temperature,
        a.bandwidth,
        wavelength_nm=wl,
        transmission=tau,
    )
    save_json(a.output, result)


if __name__ == "__main__":
    main()
