"""Petroleum characterization: from a true boiling point (TBP) curve to pseudocomponents.

A crude or a straight-run cut is not a list of compounds but a boiling curve. To use it in an equation-of-state
model the curve is cut into ranges and each range becomes a pseudocomponent with a normal boiling point (Tb), a
specific gravity (SG), a molecular weight and the critical constants the EOS needs.

Steps (all functions are plain numpy, temperatures in K inside, degrees C at the interface):

1. ``monotone_interpolate``: the TBP curve between its points. Monotone cubic Hermite spline (harmonic-mean
   slopes inside, the secant slope at both ends), so the curve never overshoots the data.
2. Cuts: each cut takes the share of liquid volume between its two temperatures and boils at the TBP of the middle
   of that volume share.
3. SG of each cut from a constant Watson factor, ``Kw = (1.8 Tb)^(1/3) / SG`` (``sg_from_watson``), or given.
4. Molecular weight (Riazi 1986), critical temperature and pressure (Riazi-Daubert), acentric factor
   (Lee-Kesler), critical compressibility (linear in the acentric factor) and critical volume of each cut.
5. Composition: mass of each cut = volume share * SG, then moles = mass / MW.

The correlations are the published ones, written here from their equations. They are validated against DWSIM
10.x pseudocomponents built the same way (tests/test_petroleum.py): every constant agrees to the digits DWSIM
prints, and the mole fractions to 1e-8.

Not included yet: the characterization that rescales SG to a bulk API gravity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KELVIN = 273.15
P_STD = 101325.0           # Pa, reference pressure of the Lee-Kesler acentric factor
R_KMOL = 8314.462618       # J/(kmol K)


# ----------------------------------------------------------------------------------------------------------------
# correlations (Tb in K, SG at 15.6 C, results in K, Pa, kg/kmol)
# ----------------------------------------------------------------------------------------------------------------
def sg_from_watson(Tb, kw: float = 11.8):
    """Specific gravity from the Watson characterization factor, Kw = (1.8 Tb)^(1/3) / SG (Tb in K)."""
    return (1.8 * np.asarray(Tb, float)) ** (1.0 / 3.0) / kw


def watson_k(Tb, sg):
    return (1.8 * np.asarray(Tb, float)) ** (1.0 / 3.0) / np.asarray(sg, float)


def mw_riazi(Tb, sg):
    """Molecular weight, Riazi (1986), for light and medium fractions (Tb 36 to 560 C, SG 0.63 to 0.97)."""
    Tb, sg = np.asarray(Tb, float), np.asarray(sg, float)
    return 42.965 * np.exp(0.0002097 * Tb - 7.78 * sg + 0.00208476 * Tb * sg) * Tb ** 1.26007 * sg ** 4.98308


def tc_riazi_daubert(Tb, sg):
    """Critical temperature [K], Riazi-Daubert (recommended for MW 70 to 300)."""
    Tb, sg = np.asarray(Tb, float), np.asarray(sg, float)
    return 9.5233 * np.exp(-0.0009314 * Tb - 0.544442 * sg + 0.00064791 * Tb * sg) * Tb ** 0.81067 * sg ** 0.53691


def pc_riazi_daubert(Tb, sg):
    """Critical pressure [Pa], Riazi-Daubert (recommended for MW 70 to 300)."""
    Tb, sg = np.asarray(Tb, float), np.asarray(sg, float)
    return 3.1958e10 * np.exp(-0.008505 * Tb - 4.8014 * sg + 0.005749 * Tb * sg) * Tb ** -0.4844 * sg ** 4.0846


def omega_lee_kesler(Tc, Pc, Tb):
    """Acentric factor, Lee-Kesler (1976), from the critical constants and the boiling point (Pc in Pa)."""
    Tc, Pc, Tb = (np.asarray(v, float) for v in (Tc, Pc, Tb))
    t = Tb / Tc
    num = -np.log(Pc / P_STD) - 5.92714 + 6.09648 / t + 1.28862 * np.log(t) - 0.169347 * t ** 6
    den = 15.2518 - 15.6875 / t - 13.4721 * np.log(t) + 0.43577 * t ** 6
    return num / den


def cp_ideal_gas_kesler_lee(Kw, omega, T, *, b1_scale: float = 1e-3):
    """Ideal-gas heat capacity of a petroleum fraction [kJ/(kg K)], Kesler-Lee (1976), T in K.

        Cp = A0 + A1 T + A2 T^2 - C (B0 + B1 T + B2 T^2)
        A0 = -1.41779 + 0.11828 Kw          A1 = -(6.99724 - 8.69326 Kw + 0.27715 Kw^2) 1e-4
        A2 = -2.2582e-6                     B0 = 1.09223 - 2.48245 omega
        B1 = -(3.434 - 7.14 omega) b1_scale B2 = -(7.2661 - 9.2561 omega) 1e-7
        C  = ((12.8 - Kw)(10 - Kw) / (10 omega))^2

    ``b1_scale`` is 1e-3 in the form published in the literature that was checked (a review paper that quotes the
    correlation) and in thermo-sim. DWSIM 10.x codes 1e-4 for the same coefficient; pass ``b1_scale=1e-4`` to
    reproduce DWSIM. The two differ little for paraffins (C is small) and a lot for naphthenic and aromatic cuts,
    where checks against CoolProp favour 1e-3 (tests/test_petroleum.py)."""
    Kw, w, T = (np.asarray(v, float) for v in (Kw, omega, T))
    a0 = -1.41779 + 0.11828 * Kw
    a1 = -(6.99724 - 8.69326 * Kw + 0.27715 * Kw ** 2) * 1e-4
    a2 = -2.2582e-6
    b0 = 1.09223 - 2.48245 * w
    b1 = -(3.434 - 7.14 * w) * b1_scale
    b2 = -(7.2661 - 9.2561 * w) * 1e-7
    c = ((12.8 - Kw) * (10.0 - Kw) / (10.0 * w)) ** 2
    return a0 + a1 * T + a2 * T ** 2 - c * (b0 + b1 * T + b2 * T ** 2)


def zc_from_omega(omega):
    """Critical compressibility from the acentric factor, Zc = 0.291 - 0.080 omega (also the Rackett parameter)."""
    return 0.291 - 0.080 * np.asarray(omega, float)


def critical_volume(Tc, Pc, zc, R: float = R_KMOL):
    """Critical volume [m3/kmol] from Zc: Vc = Zc R Tc / Pc (Pc in Pa, R in J/(kmol K))."""
    return np.asarray(zc, float) * R * np.asarray(Tc, float) / np.asarray(Pc, float)


# ----------------------------------------------------------------------------------------------------------------
# interpolation of the TBP curve
# ----------------------------------------------------------------------------------------------------------------
def monotone_interpolate(x, y, xq):
    """Monotone cubic Hermite interpolation of (x, y) at xq (x increasing).

    Interior slopes are the weighted harmonic mean of the neighbouring secants (zero where they change sign), the
    end slopes are the end secants. Between the data points the curve is monotone if the data are; outside the
    range it is held at the end values."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError('x must be a strictly increasing 1-D array with at least two points')
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros_like(y)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, x.size - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    xq = np.asarray(xq, float)
    xc = np.clip(xq, x[0], x[-1])
    k = np.clip(np.searchsorted(x, xc, side='right') - 1, 0, x.size - 2)
    s = (xc - x[k]) / h[k]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * y[k] + h10 * h[k] * m[k] + h01 * y[k + 1] + h11 * h[k] * m[k + 1]


def _vol_at(vol, tbp, t):
    """Volume percent distilled at temperature t, linear between the TBP points (100 above the last one)."""
    for i in range(1, len(tbp)):
        if t <= tbp[i]:
            return vol[i - 1] + (vol[i] - vol[i - 1]) * (t - tbp[i - 1]) / (tbp[i] - tbp[i - 1])
    return 100.0


# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pseudocomponent:
    name: str
    Tb: float            # K
    sg: float            # 15.6 C / 15.6 C
    MW: float            # kg/kmol
    Tc: float            # K
    Pc: float            # bar
    omega: float
    Zc: float
    Vc: float            # m3/kmol
    vol_percent: float   # liquid volume percent of the characterized stream
    mass_fraction: float
    mole_fraction: float


def characterize_tbp(vol_percent, tbp_C, cut_points_C, *, watson_k: float | None = 11.8, sg=None):
    """Pseudocomponents of a stream from its TBP curve.

    vol_percent, tbp_C: the TBP curve (volume percent distilled and temperature in C, both increasing).
    cut_points_C: the temperatures that bound the cuts, including the first and the last one: n+1 temperatures
        give n pseudocomponents.
    watson_k: constant Watson factor that fixes the SG of every cut (default 11.8). Ignored if ``sg`` is given.
    sg: optional specific gravity of each cut (length n), used instead of the Watson factor.

    Returns the list of ``Pseudocomponent``, lightest first, with mass and mole fractions of the characterized
    stream (the cuts only: whatever lies outside the first and last cut point is not part of it)."""
    vol = np.asarray(vol_percent, float)
    tbp = np.asarray(tbp_C, float)
    cuts = np.asarray(cut_points_C, float)
    if cuts.size < 2 or np.any(np.diff(cuts) <= 0):
        raise ValueError('cut_points_C must be increasing with at least two temperatures')
    lo_v = np.array([_vol_at(vol, tbp, t) for t in cuts[:-1]])
    hi_v = np.array([_vol_at(vol, tbp, t) for t in cuts[1:]])
    share = hi_v - lo_v
    if np.any(share <= 0):
        raise ValueError('a cut holds no volume: check the cut points against the TBP curve')
    Tb = monotone_interpolate(vol, tbp, 0.5 * (lo_v + hi_v)) + KELVIN
    sgv = np.asarray(sg, float) if sg is not None else sg_from_watson(Tb, watson_k)
    if sgv.shape != Tb.shape:
        raise ValueError('sg must have one value per cut')
    mw = mw_riazi(Tb, sgv)
    Tc = tc_riazi_daubert(Tb, sgv)
    Pc = pc_riazi_daubert(Tb, sgv)
    w = omega_lee_kesler(Tc, Pc, Tb)
    zc = zc_from_omega(w)
    vc = critical_volume(Tc, Pc, zc)
    mass = share * sgv
    mass /= mass.sum()
    mol = mass / mw
    mol /= mol.sum()
    return [Pseudocomponent(f'NBP {Tb[i] - KELVIN:.0f}C', float(Tb[i]), float(sgv[i]), float(mw[i]), float(Tc[i]),
                            float(Pc[i] / 1e5), float(w[i]), float(zc[i]), float(vc[i]), float(share[i]), float(mass[i]), float(mol[i]))
            for i in range(Tb.size)]


# ----------------------------------------------------------------------------------------------------------------
# bridge to the rest of the library
# ----------------------------------------------------------------------------------------------------------------
def component_table(pseudocomponents, *, cp_b1_scale: float = 1e-3, template=None):
    """Rows of the component table (same columns as ``load_database()``) for a list of pseudocomponents, to be
    used as ``component_data`` of a ``Stream`` or a column.

    Fills what the cubic EOS and the enthalpy need: MM, Tc, Pc, Vc, w, Z_RA and the ideal-gas Cp polynomial of the
    Kesler-Lee correlation (exactly quadratic in T, converted to J/(mol K)) valid for 100 to 2500 K. The enthalpy of
    formation and of Gibbs energy of formation are zero (consistent for any process without reactions) and ``n_gas_el`` is 1, so the formation entropy term vanishes and the entropies are finite. Everything else (liquid properties,
    transport) is left empty: the equilibrium and enthalpy calculations do not use it. Component names are the
    pseudocomponent names without spaces ('NBP59C'); ``Stream`` compares them in lower case.

    ``cp_b1_scale``: see ``cp_ideal_gas_kesler_lee``; 1e-4 reproduces DWSIM 10.x."""
    import pandas as pd

    if template is None:
        from .database import load_database
        template = load_database()
    cols = list(template.columns)
    rows = []
    for p in pseudocomponents:
        kw = float(watson_k(p.Tb, p.sg))
        # Cp(T) / MW is quadratic: evaluate at three temperatures and solve for the exact coefficients
        T3 = np.array([300.0, 600.0, 900.0])
        cp3 = cp_ideal_gas_kesler_lee(kw, p.omega, T3, b1_scale=cp_b1_scale) * p.MW
        c2, c1, c0 = np.polyfit(T3, cp3, 2)
        row = {k: np.nan for k in cols}
        row.update({'Component': p.name.replace(' ', ''), 'CoolProp_fluid': '', 'MM': p.MW, 'Tc (K)': p.Tc,
                    'Pc (bar)': p.Pc, 'Vc (cm3/mol)': p.Vc * 1000.0, 'w': p.omega, 'Z_RA': p.Zc,
                    'A_Cp_Gas': c0, 'B_Cp_Gas': c1, 'C_Cp_Gas': c2, 'Tmin_Cp_Gas': 100.0, 'Tmax_Cp_Gas': 2500.0,
                    'hf_298_k': 0.0, 'gf_298_k': 0.0, 'n_gas_el': 1.0})
        for c in cols:                         # higher-order coefficients of the ideal-gas Cp polynomial (D, E, ... of
            if c.endswith('_Cp_Gas') and len(c) == 8 and c[0] not in 'ABC':   # however many the database has)
                row[c] = 0.0
        rows.append(row)
    # a column name that the template does not have would be dropped silently and its values (for instance the
    # enthalpy of formation) would come out empty, which turns every enthalpy into nan
    need = ['Component', 'MM', 'Tc (K)', 'Pc (bar)', 'Vc (cm3/mol)', 'w', 'Z_RA', 'A_Cp_Gas', 'B_Cp_Gas', 'C_Cp_Gas',
            'hf_298_k', 'gf_298_k']
    missing = [k for k in need if k not in cols]
    if missing:
        raise KeyError(f"the component table template lacks the columns {missing}; columns found: {cols}")
    table = pd.DataFrame(rows)[cols]
    bad = [k for k in need[1:] if not np.isfinite(table[k].to_numpy(dtype=float)).all()]
    if bad:
        raise ValueError(f"non-finite values in the pseudocomponent table columns {bad}")
    return table