"""Sequential spectral fit used by the current scene-heating calculation.
Extracted numerical functions; collection geometry and Rth are applied in stage 08.
"""

from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

DEFAULT_T = 298.15
DEFAULT_F = 0.0
S_BOUNDS = (0.0, 2.0)
G_BOUNDS = (0.0, 2.0)
T_BOUNDS = (500.0, 3000.0)
F_BOUNDS = (0.0, 1.0)
M_SMOKE = (None, 600.0)
M_VEG = (600.0, 800.0)
BB_FIT_WL_MAX_NM = 2400.0
BB_CASE1_WL_MIN_NM = 2200.0
MAXREF_THR = 1.0
WINDOW_BACK_NM = 500.0
EXCLUDE_BANDS_NM = [(1050.0, 1200.0), (1300.0, 1500.0)]


def _mask_range_nm(
    wl_nm: np.ndarray, lo_hi: Tuple[Optional[float], Optional[float]]
) -> np.ndarray:
    """Build a wavelength mask for a (lo, hi) range in nm, inclusive."""
    lo, hi = lo_hi
    m = np.ones_like(wl_nm, dtype=bool)
    if lo is not None:
        m &= wl_nm >= float(lo)
    if hi is not None:
        m &= wl_nm <= float(hi)
    return m


def _pick_col(
    df: pd.DataFrame, include_any: Tuple[str, ...], include_all: Tuple[str, ...] = ()
) -> str:
    """Pick the first column whose name matches keywords (case-insensitive)."""
    cols = list(df.columns)
    for c in cols:
        s = str(c).strip().lower()
        if include_all and (not all((k in s for k in include_all))):
            continue
        if include_any and (not any((k in s for k in include_any))):
            continue
        return c
    raise ValueError(
        f"Cannot find column with include_any={include_any} include_all={include_all}."
    )


def load_astmg173_global_tilt(xls_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load ASTM G173 Global tilt from .xls.

    Returns:
      wl_nm (N,), E (N,) where E in W/m^2/nm.
    """
    try:
        df0 = pd.read_excel(xls_path, sheet_name=0, header=None)
    except Exception as e:
        raise RuntimeError(
            f"Failed to read {xls_path}. If this is .xls, you may need: pip install xlrd. Original error: {e}"
        )
    header_row = None
    for i in range(min(len(df0), 80)):
        row = df0.iloc[i, :].astype(str)
        if row.str.contains("wvlgth", case=False, na=False).any():
            header_row = i
            break
    if header_row is None:
        raise ValueError(
            "Cannot find header row containing 'Wvlgth' in ASTM G173 .xls."
        )
    df = pd.read_excel(xls_path, sheet_name=0, header=header_row)
    df = df.dropna(axis=1, how="all")
    col_wl = _pick_col(df, include_any=("wvlgth", "wavelength"))
    col_gt = _pick_col(df, include_any=("global",), include_all=("tilt",))
    wl = pd.to_numeric(df[col_wl], errors="coerce").to_numpy(dtype=np.float64)
    E = pd.to_numeric(df[col_gt], errors="coerce").to_numpy(dtype=np.float64)
    m = np.isfinite(wl) & np.isfinite(E)
    wl = wl[m]
    E = E[m]
    if wl.size < 4:
        raise ValueError("ASTMG173 Global tilt data too short after parsing.")
    order = np.argsort(wl)
    return (wl[order].astype(np.float64), E[order].astype(np.float64))


def planck_radiance_w_m2_sr_nm(
    wavelength_nm: np.ndarray, T_K: np.ndarray
) -> np.ndarray:
    """Planck spectral radiance B_lambda in W/(m^2*sr*nm)."""
    h = 6.62607015e-34
    c = 299792458.0
    k = 1.380649e-23
    wl_m = np.asarray(wavelength_nm, dtype=np.float64) * 1e-09
    wl_m = np.clip(wl_m, 1e-12, None)
    T = np.asarray(T_K, dtype=np.float64)
    T = np.clip(T, 1.0, None)
    wl_col = wl_m.reshape(-1, 1)
    T_row = T.reshape(1, -1)
    x = h * c / (wl_col * k * T_row)
    x = np.clip(x, 1e-06, 700.0)
    numerator = 2.0 * h * c**2 / wl_col**5
    denom = np.expm1(x)
    denom = np.where(denom <= 0.0, np.inf, denom)
    B_per_m = numerator / denom
    B_per_nm = B_per_m / 1000000000.0
    return B_per_nm.astype(np.float64)


def planck_radiance_1d(wavelength_nm: np.ndarray, T: float) -> np.ndarray:
    """Planck spectral radiance (1D wavelength) in W/(m^2*sr*nm)."""
    wl = np.asarray(wavelength_nm, dtype=np.float64).ravel()
    B = planck_radiance_w_m2_sr_nm(wl, np.asarray([float(T)], dtype=np.float64))
    return B[:, 0]


def _sun_cos_from_elevation(sun_elevation_deg: float) -> float:
    """Compute cos(SZA) from sun elevation angle in degrees."""
    sza_deg = 90.0 - float(sun_elevation_deg)
    c = float(np.cos(np.deg2rad(sza_deg)))
    return max(c, 0.0)


def _fit_scale_through_origin(
    x: np.ndarray, y: np.ndarray, bounds: Tuple[float, float]
) -> float:
    """Fit y = a*x with bounds, return a. x,y must be 1D."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2 or y.size < 2:
        return 0.0

    def f_lin(xx: np.ndarray, a: float) -> np.ndarray:
        return a * xx

    try:
        popt, _ = curve_fit(f_lin, x, y, bounds=bounds, maxfev=5000)
        return float(popt[0])
    except Exception:
        return 0.0


def fit_pixel_s_g_f_T_reflectance(
    refl_spectrum: np.ndarray,
    wl: np.ndarray,
    rho_smoke: np.ndarray,
    rho_veg: np.ndarray,
    solar_global_tilt_irradiance: np.ndarray,
    sun_elevation_deg: float,
) -> Tuple[float, float, float, float, float]:
    """
    Fit s,g in reflectance domain using windows M_SMOKE / M_VEG,
    then fit (f,T) as BB-equivalent reflectance:

      refl ≈ s*rho_smoke + g*rho_veg + (f*B_lambda(T)) / (E*cos(SZA)/pi)

    Returns (s, g, f, T, bb_rmse) where bb_rmse is RMSE in reflectance domain over BB fit window.
    """
    wl = np.asarray(wl, dtype=np.float64).ravel()
    sp = np.asarray(refl_spectrum, dtype=np.float64).ravel()
    sp = np.where(np.isfinite(sp), sp, 0.0)
    sp = np.where(sp < 0.0, 0.0, sp)
    rho_smoke = np.asarray(rho_smoke, dtype=np.float64).ravel()
    rho_veg = np.asarray(rho_veg, dtype=np.float64).ravel()
    E = np.asarray(solar_global_tilt_irradiance, dtype=np.float64).ravel()
    if not wl.size == sp.size == rho_smoke.size == rho_veg.size == E.size:
        return (0.0, 0.0, DEFAULT_F, DEFAULT_T, np.nan)
    m_smoke = _mask_range_nm(wl, M_SMOKE)
    x_s = rho_smoke[m_smoke]
    y_s = sp[m_smoke]
    s_fit = _fit_scale_through_origin(x_s, y_s, S_BOUNDS)
    sp1 = sp - s_fit * rho_smoke
    sp1 = np.where(sp1 < 0.0, 0.0, sp1)
    m_veg = _mask_range_nm(wl, M_VEG)
    x_g = rho_veg[m_veg]
    y_g = sp1[m_veg]
    g_fit = _fit_scale_through_origin(x_g, y_g, G_BOUNDS)
    sp2 = sp1 - g_fit * rho_veg
    sp2 = np.where(sp2 < 0.0, 0.0, sp2)
    sp_max = float(np.max(sp)) if sp.size > 0 else 0.0
    if sp_max < float(MAXREF_THR):
        m_bb = wl >= float(BB_CASE1_WL_MIN_NM)
    else:
        hit_idx = (
            int(np.argmax(sp >= float(MAXREF_THR)))
            if np.any(sp >= float(MAXREF_THR))
            else int(np.argmax(sp))
        )
        wl_hit = float(wl[hit_idx])
        wl0 = wl_hit - float(WINDOW_BACK_NM)
        m_bb = (wl >= wl0) & (wl <= wl_hit)
    m_excl = np.zeros_like(wl, dtype=bool)
    for lo, hi in EXCLUDE_BANDS_NM:
        m_excl |= (wl >= float(lo)) & (wl <= float(hi))
    m_bb = m_bb & ~m_excl & (wl <= float(BB_FIT_WL_MAX_NM))
    wl_bb = wl[m_bb]
    y_bb = sp2[m_bb]
    if wl_bb.size < 4 or np.all(y_bb <= 0.0):
        return (s_fit, g_fit, DEFAULT_F, DEFAULT_T, np.nan)
    cos_sza = _sun_cos_from_elevation(sun_elevation_deg)
    k_spec = (E * cos_sza / np.pi).astype(np.float64, copy=False)
    k_bb = k_spec[m_bb]
    k_bb = np.where(k_bb > 0.0, k_bb, np.nan)

    def bb_model(_wl_nm: np.ndarray, T: float, f: float) -> np.ndarray:
        return f * planck_radiance_1d(wl_bb, T) / k_bb

    p0 = (1500.0, 0.001)
    bounds = ([T_BOUNDS[0], F_BOUNDS[0]], [T_BOUNDS[1], F_BOUNDS[1]])
    try:
        popt, _ = curve_fit(bb_model, wl_bb, y_bb, p0=p0, bounds=bounds, maxfev=20000)
        T_fit, f_fit = (float(popt[0]), float(popt[1]))
        y_hat = f_fit * planck_radiance_1d(wl_bb, T_fit) / k_bb
        r = y_bb - y_hat
        bb_rmse = float(np.sqrt(np.mean(r * r))) if r.size > 0 else np.nan
        return (s_fit, g_fit, f_fit, T_fit, bb_rmse)
    except Exception:
        return (s_fit, g_fit, DEFAULT_F, DEFAULT_T, np.nan)


def integrate_exitance_over_wl_chunked(
    wl_nm: np.ndarray,
    T_map: np.ndarray,
    tau_on_wl: Optional[np.ndarray] = None,
    *,
    chunk: int = 50000,
) -> np.ndarray:
    """
    Integrate spectral exitance over wavelength for each pixel in chunks.

    Returns integ (H,W) where:
      integ = ∫ [pi * B_lambda(T)] * tau(lambda) dλ    in W/m^2
    """
    wl = np.asarray(wl_nm, dtype=np.float64).ravel()
    if wl.size < 2:
        raise ValueError("Wavelength grid too short.")
    T = np.asarray(T_map, dtype=np.float64)
    H, W = T.shape
    T_flat = T.reshape(-1)
    if tau_on_wl is None:
        tau = np.ones_like(wl, dtype=np.float64)
    else:
        tau = np.asarray(tau_on_wl, dtype=np.float64).ravel()
        if tau.shape != wl.shape:
            raise ValueError("tau_on_wl must match wl_nm shape.")
    out = np.zeros(T_flat.size, dtype=np.float64)
    n = T_flat.size
    step = max(1, int(chunk))
    tau_col = tau.reshape(-1, 1)
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        Tb = T_flat[i0:i1]
        B = planck_radiance_w_m2_sr_nm(wl, Tb)
        M = np.pi * B
        integ = np.trapezoid(M * tau_col, wl, axis=0)
        out[i0:i1] = integ
    return out.reshape(H, W)
