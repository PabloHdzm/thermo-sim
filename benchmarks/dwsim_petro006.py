"""petro-006 of the column benchmark with the pseudocomponents that the DWSIM 10.3.0 petroleum assistant generates
from the same TBP curve (6 cuts: DWSIM adds the tail from 485 to 500 C that the benchmark leaves out), for a
comparison of column profiles with the same inputs.

    python benchmarks/dwsim_petro006.py                    # reflux ratio 1.5, bottoms 20 mol/s (the benchmark case)
    python benchmarks/dwsim_petro006.py --R 1.5 --B 30     # a case that thermo-sim solves

Prints the summary and writes benchmarks/results/dwsim_petro006_R<R>_B<B>.csv with the profiles.
The DWSIM assistant settings: TBP curve of petro-006, cut points 30, 121, 212, 303, 394, 485 C, Riazi-Daubert (Tc, Pc),
Lee-Kesler (acentric factor), Riazi-Al-Sahhaf (SG), Riazi (MW).
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from thermo_sim import METHODS, Stream                                                    # noqa: E402
from thermo_sim.petroleum import Pseudocomponent, component_table, critical_volume, zc_from_omega  # noqa: E402
from thermo_sim.unitops.column import RigorousColumn                                      # noqa: E402

K = 273.15
# name, mole fraction, NBP (C), SG, MW (kg/kmol), Tc (C), Pc (bar), acentric factor (as printed by DWSIM)
DWSIM_CUTS = [
    ('C_3650_NBP_75', 0.341347, 75.5, 0.713583, 89.1547, 253.34, 33.0992, 0.26428),
    ('C_3650_NBP_166', 0.24211, 166.5, 0.780753, 137.53, 354.771, 24.5632, 0.385745),
    ('C_3650_NBP_257', 0.176303, 257.5, 0.830894, 200.993, 447.069, 18.3767, 0.523631),
    ('C_3650_NBP_348', 0.130067, 348.5, 0.870699, 285.494, 532.445, 13.9771, 0.683435),
    ('C_3650_NBP_439', 0.0967197, 439.5, 0.90391, 398.571, 612.445, 10.8299, 0.873864),
    ('C_3650_NBP_492', 0.0134532, 492.5, 0.921208, 481.369, 657.077, 9.41905, 1.00396),
]


def main(R: float, B: float) -> None:
    warnings.simplefilter('ignore')
    cuts = []
    for n, x, tb, sg, mw, tc, pc, w in DWSIM_CUTS:
        zc = float(zc_from_omega(w))
        cuts.append(Pseudocomponent(n, tb + K, sg, mw, tc + K, pc, w, zc, float(critical_volume(tc + K, pc * 1e5, zc)),
                                    0.0, 0.0, x))
    table = component_table(cuts, cp_b1_scale=1e-4)
    z = {r.Component.lower(): c.mole_fraction for r, c in zip(table.itertuples(), cuts)}
    feed = Stream('feed', fm=None, comp_mass=None, fn=0.1, comp_mol=z, V_frac=0.7, T=450.0, P=1.5, Tref=298.15,
                  Pref=1.01325, psat_factor=None, gamma=None, component_data=table, kij=None, method=METHODS['PR'],
                  emit_warnings=False)
    print(f"feed 100 mol/s, vapor fraction 0.7 at 1.5 bar -> T = {feed.T:.2f} K")
    col = RigorousColumn(25, 11, 1.5, reflux_ratio=R, bottoms_flow=B, pressure_drop=0.3)
    t0 = time.time()
    res = col.solve(feed)
    print(f"R {R:g}, B {B:g} mol/s: converged {res.converged} ({res.method_used}, {res.iterations} iterations, "
          f"residual {res.residual:.1e}, {time.time() - t0:.1f} s)")
    for note in res.notes:
        print('  note:', note)
    if res.converged:
        print(f"D {res.D:.3f} mol/s  Qc {res.Qc_kW:.2f} kW  Qr {res.Qr_kW:.2f} kW  "
              f"T top {res.T[0]:.3f} K  T bottom {res.T[-1]:.3f} K")
        out = Path(__file__).resolve().parent / 'results' / f'dwsim_petro006_R{R:g}_B{B:g}.csv'
        out.parent.mkdir(exist_ok=True)
        res.profile().to_csv(out)
        print('profiles ->', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--R', type=float, default=1.5)
    ap.add_argument('--B', type=float, default=20.0)
    a = ap.parse_args()
    main(a.R, a.B)
