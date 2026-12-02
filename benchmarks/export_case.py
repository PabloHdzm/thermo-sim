"""Print and save the inputs of one benchmark column so that it can be run in another simulator.

    python benchmarks/export_case.py petro-006

Writes benchmarks/results/<case>_components.csv (one row per pseudocomponent: the database row built by
``component_table`` plus its mole fraction in the feed) and prints the operating conditions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import column_bench as cb                                   # noqa: E402


def main(case_id: str) -> None:
    cases = {c['id']: c for c in cb._cases(False)}
    c = cases[case_id]
    feed, kw = cb._build(c)
    print(f"{case_id}  family {c['family']}  pair of the benchmark {c['pair']} (the standard one, reflux ratio + bottoms flow, is below)")
    F = float(feed.fn) * 1000.0
    print(f"feed {F:g} mol/s, vapor fraction {c['vf']:g}, P {c['P']:g} bar (flash VF-P)")
    print(f"stages {kw['n_stages']} (1 condenser, {kw['n_stages']} reboiler), feed stage {kw['feed_stage']}, "
          f"P top {kw['P_top']:g} bar, total pressure drop {kw['pressure_drop']:g} bar (linear)")
    print(f"reflux ratio {kw['reflux_ratio']:g}, bottoms {kw['bottoms_flow']:g} mol/s, side draws {kw.get('side_draws', [])}")
    if c['family'] != 'petro':
        print('composition', dict(zip(feed.names, np.asarray(feed.z, float))))
        return
    from thermo_sim.petroleum import characterize_tbp, component_table
    v = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], float)
    t = c['t_lo'] + (c['t_hi'] - c['t_lo']) * (v / 100.0) ** c['curve']
    cuts_t = np.linspace(t[0], t[-1] * 0.97, c['ncuts'] + 1)
    cuts = characterize_tbp(v, t, cuts_t, watson_k=11.8)
    table = component_table(cuts, cp_b1_scale=1e-4)
    table['mole_fraction'] = [p.mole_fraction for p in cuts]
    out = Path(__file__).resolve().parent / 'results' / f'{case_id}_components.csv'
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\n{len(cuts)} pseudocomponents -> {out}")
    print(table.to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1])
