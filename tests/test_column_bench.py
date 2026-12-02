"""Smoke test of benchmarks/column_bench.py: the harness runs and reports on two small cases."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'benchmarks'))
import column_bench as cb  # noqa: E402


def test_bench_runs_a_binary_and_a_petroleum_case():
    base = dict(jf_frac=0.5, R=3.0, B_frac=0.5, vf=0.0, P=1.01325, draws=[])
    cases = [dict(id='t-btx', family='btx', N=12, zl=0.5, pair='R+BR', **base),
             dict(id='t-pet', family='petro', N=15, ncuts=5, t_lo=60.0, t_hi=300.0, curve=1.0, pair='std',
                  **{**base, 'B_frac': 0.35, 'P': 2.0})]
    rows = [cb.run_case(c) for c in cases]
    assert [r['status'] for r in rows] == ['ok', 'ok']
    assert all(r['direct_ok'] and not r['wrong_solution'] for r in rows)
    assert set(rows[0]['margin']) == {'1e-13', '1e-08', '0.001'}
    text = cb.summarize(rows)
    assert 'btx' in text and 'petro' in text
