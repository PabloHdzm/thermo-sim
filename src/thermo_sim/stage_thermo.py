"""Thermodynamic functions of one equilibrium stage, for column solvers.

A `Stream` computes much more than a stage needs (flash, stability, densities, ...) and is too slow to be called
thousands of times per Newton iteration. `StageThermo` takes the property method of a template stream (normally the
column feed) and offers the three things a MESH solver needs, as cheap functions of (T, P, composition):

    ln_K(T, P, x, y)    ln(phi_L(x) / phi_V(y))      equilibrium ratio of each component
    h_liquid(T, P, x)   molar enthalpy of the liquid [J/mol]
    h_vapor(T, P, y)    molar enthalpy of the vapor  [J/mol]

The enthalpies include the formation term and are identical to what `Stream` reports for a single-phase stream of the
same composition (checked by the tests), so a column built on this class and a flowsheet built on `Stream` use one
enthalpy. This is the single place where an enthalpy is evaluated for a column: a change of the ideal-gas heat
capacity (for example to follow another simulator) goes through ``h_ig_correction`` or here, never in the column.

``h_ig_correction``: optional callable ``f(T) -> array`` of J/mol per component, added to the ideal-gas enthalpy of
both phases. Default None. It exists to separate effects when a result is compared with a simulator that uses another
ideal-gas Cp polynomial; it is not a validated model option.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .equilibrium import _lnphi
from .eos import physical_roots
from .stream import _H_ext, _cp_gas_coeffs, _cp_gas_limits


class StageThermo:
    def __init__(self, template, h_ig_correction: Callable[[float], np.ndarray] | None = None):
        self.names = [str(n).lower() for n in template.component_data['Component']]
        self.n = len(self.names)
        self.eng = template._engine
        self.eos = template._eos
        if template._liquid_model is not None:
            raise NotImplementedError('StageThermo supports the cubic EOS in both phases (no gamma-phi liquid yet).')
        cd = template.component_data
        self.Tref = float(template.Tref)
        self._C = _cp_gas_coeffs(cd)
        self._lo, self._hi = _cp_gas_limits(cd)
        self._hf = (cd['hf_298_k'] * 1000.0).to_numpy(dtype=float)
        self.MM = cd['MM'].to_numpy(dtype=float)
        self.h_ig_correction = h_ig_correction
        self._H0 = _H_ext(self._C, self._lo, self._hi, self.Tref)   # reference-temperature term, constant
        self._tcache: dict = {}
        self._acache: dict = {}

    # ------------------------------------------------------------------------------------------------------------
    def h_ig(self, T: float) -> np.ndarray:
        """Ideal-gas enthalpy of each component [J/mol] (formation term included)."""
        h = (_H_ext(self._C, self._lo, self._hi, T) - self._H0) + self._hf
        if self.h_ig_correction is not None:
            h = h + np.asarray(self.h_ig_correction(T), float)
        return h

    def ln_phi_liquid(self, T, P, x):
        return self.eng.k.phi(T, P, x, 'l')[0]

    def ln_phi_vapor(self, T, P, y):
        return self.eng.k.phi_eos(T, P, y, 'v')[0]

    def ln_K(self, T, P, x, y):
        return self.ln_phi_liquid(T, P, x) - self.ln_phi_vapor(T, P, y)

    def h_liquid(self, T, P, x) -> float:
        x = np.asarray(x, float)
        return float(x @ self.h_ig(T) + self.eos.H_residual(T, P, x, 'l'))

    def h_vapor(self, T, P, y) -> float:
        y = np.asarray(y, float)
        return float(y @ self.h_ig(T) + self.eos.H_residual(T, P, y, 'v'))

    # ------------------------------------------------------------------------------------------------------------
    # fast path for the column solver: one phase at a time, with everything that depends only on T cached
    # ------------------------------------------------------------------------------------------------------------
    def _T_terms(self, T: float):
        """(a_ij(T), a_ij(T+h), a_ij(T-h), h_ig(T), h) for the central difference of a(T); cached per temperature,
        because a Jacobian column that perturbs a composition re-evaluates the same temperature many times."""
        c = self._tcache.get(T)
        if c is None:
            if len(self._tcache) > 4096:
                self._tcache.clear()
            h = T * 1e-5
            e = self.eos
            c = (self._a(T), e.aij(T + h), e.aij(T - h), self.h_ig(T), h)
            self._tcache[T] = c
        return c

    def _a(self, T: float):
        """a_ij(T), cached (the phase calls without enthalpy only need this)."""
        a = self._acache.get(T)
        if a is None:
            if len(self._acache) > 4096:
                self._acache.clear()
            a = self._acache[T] = self.eos.aij(T)
        return a

    def phase(self, T: float, P: float, x, vapor: bool, want_h: bool = True):
        """(ln phi_i, molar enthalpy [J/mol]) of one phase of composition x with a single cubic solve.

        Same formulas as ``ln_phi_liquid``/``ln_phi_vapor`` and ``h_liquid``/``h_vapor`` (which solve the cubic
        twice and recompute a(T) and its derivative each time); results agree to rounding. ``want_h=False`` skips
        the enthalpy (returns nan)."""
        k = self.eng.k
        a0 = self._a(T)
        x = np.asarray(x, float)
        sx = a0 @ x
        am = float(x @ sx)
        bm = float(x @ k.b)
        RT = k.R * T
        P_Pa = P * 1e5
        A = am * P_Pa / RT ** 2
        B = bm * P_Pa / RT
        r = physical_roots(A, B, k.d1, k.d2)
        Z = r[-1] if vapor else r[0]
        lnphi = _lnphi(Z, A, B, sx, am, bm, k.b, k.d1, k.d2)
        if not want_h:
            return lnphi, float('nan')
        _, ap, am_, hig, h = self._T_terms(T)
        dam = (float(x @ ap @ x) - float(x @ am_ @ x)) / (2.0 * h)
        return lnphi, float(x @ hig + self.eos._H_from(T, Z, B, am, bm, dam))