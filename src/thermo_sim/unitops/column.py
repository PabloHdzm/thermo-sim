"""Rigorous distillation column (MESH equations), the DWSIM "Distillation Column".

Model (phase 1, validated against DWSIM 10.2.12.0 on the benzene/toluene tutorial column, see
reference_data/dwsim/rigorous_column_benzene_toluene.json):

* N equilibrium stages numbered from the top as in DWSIM: stage 1 is the condenser and stage N the reboiler, so the
  column has N - 2 trays. Total condenser (no vapor leaves stage 1: the vapor of stage 2 is condensed completely,
  at its bubble point, and split into reflux and distillate) and kettle reboiler (an equilibrium stage whose liquid
  is the bottoms product).
* One feed, of any thermal state, enters a stage as a whole: its liquid and vapor are added to the stage balances
  with the feed enthalpy (this is what DWSIM does, see the profile of the validation case).
* Linear pressure profile from the condenser to the reboiler (``pressure_drop`` = total drop in bar), efficiency 1.
* Liquid side draws (``side_draws=[(stage, flow in mol/s), ...]``, stages 2 to N - 1, flow fixed): the draw has the
  composition and temperature of the liquid of its stage and leaves it in addition to the liquid that goes down, so
  ``L[j]`` is the liquid that continues to the stage below (the DWSIM convention). Each draw is a ``Stream`` in
  ``ColumnResult.side_streams``.
* Specifications: one for the condenser side (reflux ratio, distillate molar flow or condenser duty) and one for the
  reboiler side (bottoms molar flow, boil-up ratio V_N / B or reboiler duty). Distillate flow and bottoms flow fix the
  same split and cannot be given together. Each one is one more equation of the system, with the distillate fraction
  of the condensate as one more unknown (a bordered row and column on the banded Jacobian). Phase 2a: validated by
  recovering the DWSIM tutorial profile; the DWSIM definitions of the boil-up ratio and the duties are the ones
  assumed here and are checked in phase 2b.

Equations per stage j (component i): material balance, equilibrium ln(y_i/x_i) = ln K_i with K_i = phi_L,i(x) /
phi_V,i(y) (the property method of the feed stream, see `StageThermo`) and energy balance. The condenser has its
material balance, equilibrium of the incipient vapor and sum y = 1 (bubble point); the reboiler replaces the energy
balance by its specification. One specification per side: condenser (reflux_ratio, distillate_flow, condenser_duty, distillate_fraction,
distillate_recovery) and reboiler (bottoms_flow, boilup_ratio, reboiler_duty, bottoms_recovery); a stage temperature
(``stage_temperature=(stage, T)``, any stage, 1 = condenser) takes the condenser side for stage 1, the reboiler side for the
last stage and the free side for a tray; the unspecified duties are explicit outputs of the energy balances.
The pairs D + B and Qc + Qr are rejected (the first fixes one split twice, the second is ill-posed).

Order of attempts in ``solve`` (``method_used`` and ``notes`` say which one worked, and the continuations warn):
Newton from the initial estimate with the composition profile through the feed composition; Newton from the
product-to-product profile; one patient Newton pass (long stall window, small damping floor); with side draws a
continuation in the draw flows (``_ramp_draws``); with reflux ratio + bottoms flow a continuation in the bottoms
flow from a split for which Newton converges (``_ramp_bottoms``); with another pair of specifications a continuation from reflux
ratio + bottoms flow to the requested values (``_homotopy``). Convergence means a scaled residual below ``tol``, or
below 1e-7 when trace flows stop it from going lower (``notes`` says so).

Solver ``'naphtali_sandholm'``: Newton on all the unknowns at once (ln of the component flows of liquid and vapor and
T of each stage, (2C + 1) N unknowns), analytic structure of a block tridiagonal Jacobian evaluated by finite
differences with stage coloring (3 colors, each one perturbs one variable of every third stage at once), damping on
the step and a backtracking line search. Logs of the flows keep every flow positive and give relative accuracy to
trace components. The converged solution does not depend on the algorithm: the same equations have the same
solution in the DWSIM Wang-Henke, Naphtali-Sandholm and Inside-Out options up to their convergence tolerance
(1e-5 in DWSIM), so the validation compares profiles and not iteration paths.

Specification values: ``distillate_flow`` and ``bottoms_flow`` in mol/s, ``condenser_duty`` and ``reboiler_duty`` in kW
(positive magnitudes), ``distillate_recovery=(component, r)`` and ``bottoms_recovery=(component, r)`` the fraction of the component fed that
leaves in that product, ``distillate_fraction=(component, x)`` the mole fraction of a component in the distillate
(total condenser: the condensate composition; mole basis only, as chosen in the DWSIM specification), ``reflux_ratio`` = reflux / distillate, ``boilup_ratio`` = V_N / B (vapor leaving the reboiler
over the bottoms flow).

Signs: ``Qc_kW`` is the heat removed in the condenser and ``Qr_kW`` the heat added in the reboiler, both positive
(DWSIM prints the reboiler duty as a negative number).

Flows: ``L[j]`` is the liquid leaving stage j (for the condenser, the reflux; for a stage with a side draw, what is left
after the draw), ``V[j]`` the vapor leaving stage j
(0 for a total condenser), both in mol/s, as the DWSIM profile tables. The feed flow is read from ``Stream.fn``
(kmol/s) and ``bottoms_flow`` is given in mol/s; the product streams are returned in kmol/s like any ``Stream``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from ..stage_thermo import StageThermo


@dataclass
class ColumnResult:
    names: list
    converged: bool
    iterations: int
    residual: float                        # max |scaled residual| at the solution
    T: np.ndarray                          # [K] per stage
    P: np.ndarray                          # [bar]
    L: np.ndarray                          # [mol/s] liquid leaving the stage (reflux for the condenser)
    V: np.ndarray                          # [mol/s] vapor leaving the stage
    x: np.ndarray                          # liquid mole fractions (N x C)
    y: np.ndarray                          # vapor mole fractions (N x C)
    D: float                               # distillate [mol/s]
    B: float                               # bottoms [mol/s]
    reflux_ratio: float
    Qc_kW: float
    Qr_kW: float
    distillate: object = None              # Stream (saturated liquid at the condenser)
    bottoms: object = None                 # Stream (liquid leaving the reboiler)
    energy_balance_error_kW: float = np.nan
    notes: list = field(default_factory=list)
    boilup_ratio: float = np.nan           # V_N / B
    side_streams: list = field(default_factory=list)   # one Stream per side draw, in the order given
    side_draws: list = field(default_factory=list)     # [(stage, flow mol/s)]
    method_used: str = 'newton'            # 'newton' or 'homotopy' (continuation fallback)

    def profile(self):
        """pandas DataFrame with the profiles, one row per stage."""
        import pandas as pd
        cols = {'T_K': self.T, 'P_bar': self.P, 'L_mol_s': self.L, 'V_mol_s': self.V}
        for i, n in enumerate(self.names):
            cols[f'x_{n}'] = self.x[:, i]
        for i, n in enumerate(self.names):
            cols[f'y_{n}'] = self.y[:, i]
        return pd.DataFrame(cols, index=np.arange(1, len(self.T) + 1))


class RigorousColumn:
    _SOLVERS = ('naphtali_sandholm',)

    _COND = ('reflux_ratio', 'distillate_flow', 'condenser_duty', 'distillate_fraction',
            'distillate_recovery')
    _REB = ('bottoms_flow', 'boilup_ratio', 'reboiler_duty', 'bottoms_recovery')

    def __init__(self, n_stages: int, feed_stage: int, P_top: float, *, reflux_ratio: float | None = None,
                 distillate_flow: float | None = None, condenser_duty: float | None = None,
                 bottoms_flow: float | None = None, boilup_ratio: float | None = None,
                 reboiler_duty: float | None = None,
                 distillate_fraction: tuple[str, float] | None = None, distillate_recovery: tuple[str, float] | None = None,
                 bottoms_recovery: tuple[str, float] | None = None, stage_temperature: tuple[int, float] | None = None,
                 fraction_basis: str = 'mole',
                 pressure_drop: float = 0.0, side_draws: list | None = None, condenser: str = 'total',
                 efficiency: float = 1.0, solver: str = 'naphtali_sandholm', tol: float = 1e-10,
                 max_iter: int = 200, h_ig_correction=None, initial_guess: dict | None = None):
        if solver not in self._SOLVERS:
            raise NotImplementedError(f"solver {solver!r}: available {self._SOLVERS}")
        if condenser != 'total':
            raise NotImplementedError("only the total condenser is validated")
        if not np.isfinite(pressure_drop) or pressure_drop < 0.0:
            raise ValueError("pressure_drop is the total drop from the top to the bottom stage [bar], zero or positive")
        self.side = []                            # [(0-based stage, flow mol/s)]
        for item in (side_draws or []):
            try:
                st, fl = item
                st, fl = int(st), float(fl)
            except (TypeError, ValueError):
                raise ValueError("side_draws must be a list of (stage number, flow [mol/s])") from None
            if not 2 <= st <= n_stages - 1:
                raise ValueError(f"side draw stage must be between 2 and {n_stages - 1} (not the condenser or the reboiler)")
            if not np.isfinite(fl) or fl <= 0.0:
                raise ValueError("side draw flows must be positive")
            if any(st - 1 == k for k, _ in self.side):
                raise ValueError(f"two side draws on stage {st}: give one flow per stage")
            self.side.append((st - 1, fl))
        self.Usum = float(sum(f for _, f in self.side))
        if efficiency != 1.0:
            raise NotImplementedError("stage efficiencies other than 1 are not validated yet")
        if fraction_basis != 'mole':
            raise NotImplementedError("distillate_fraction is validated on a mole basis only")
        self.comp_c = None                        # component of a composition-type condenser specification
        self.comp_r = None                        # component of a composition-type reboiler specification

        def _comp_spec(arg, label):
            try:
                comp, xval = arg
            except (TypeError, ValueError):
                raise ValueError(f"{label} must be (component name, fraction)") from None
            if not 0.0 < float(xval) < 1.0:
                raise ValueError(f"{label} must be between 0 and 1")
            return str(comp), float(xval)

        if distillate_fraction is not None:
            self.comp_c, distillate_fraction = _comp_spec(distillate_fraction, "the distillate mole fraction")
        if distillate_recovery is not None:
            self.comp_c, distillate_recovery = _comp_spec(distillate_recovery, "the distillate recovery")
        if bottoms_recovery is not None:
            self.comp_r, bottoms_recovery = _comp_spec(bottoms_recovery, "the bottoms recovery")
        given = dict(reflux_ratio=reflux_ratio, distillate_flow=distillate_flow, condenser_duty=condenser_duty,
                     distillate_fraction=distillate_fraction, distillate_recovery=distillate_recovery,
                     bottoms_recovery=bottoms_recovery, bottoms_flow=bottoms_flow, boilup_ratio=boilup_ratio, reboiler_duty=reboiler_duty)
        cond = [k for k in self._COND if given[k] is not None]
        reb = [k for k in self._REB if given[k] is not None]
        self.stage_T = None                       # 0-based stage of a temperature specification
        if stage_temperature is not None:
            try:
                st, Tv = stage_temperature
                st, Tv = int(st), float(Tv)
            except (TypeError, ValueError):
                raise ValueError("stage_temperature must be (stage number, temperature [K])") from None
            if not 1 <= st <= n_stages:
                raise ValueError(f"stage_temperature: stage must be between 1 and {n_stages}")
            self.stage_T = st - 1
            given['stage_temperature'] = Tv
            # stage 1 (condenser) is a condenser-side specification, the last stage a reboiler-side one, and a tray
            # takes the side that is still free
            if st == 1:
                cond.append('stage_temperature')
            elif st == n_stages:
                reb.append('stage_temperature')
            elif not cond:
                cond.append('stage_temperature')
            else:
                reb.append('stage_temperature')
        if len(cond) != 1 or len(reb) != 1:
            raise ValueError("give exactly one condenser specification "
                             f"({', '.join(self._COND)}) and one reboiler specification ({', '.join(self._REB)})")
        if cond[0] == 'condenser_duty' and reb[0] == 'reboiler_duty':
            raise ValueError("condenser_duty and reboiler_duty together are ill-posed (only their difference is fixed "
                             "by the overall energy balance); specify one duty and a flow or ratio")
        if cond[0] == 'distillate_flow' and reb[0] == 'bottoms_flow':
            raise ValueError("distillate_flow and bottoms_flow fix the same split (D + B = F) and cannot be "
                             "given together")
        if any(given[k] <= 0.0 for k in cond + reb):
            raise ValueError("specification values must be positive")
        if n_stages < 4:
            raise ValueError("n_stages must be at least 4 (condenser, two trays, reboiler)")
        if not 2 <= feed_stage <= n_stages - 1:
            raise ValueError("feed_stage must be between 2 and n_stages - 1 (stage 1 is the condenser)")
        self.N = int(n_stages)
        self.feed_stage = int(feed_stage)
        self.P_top = float(P_top)
        self.pressure_drop = float(pressure_drop)
        self.spec_c = (cond[0], float(given[cond[0]]))
        self.spec_r = (reb[0], float(given[reb[0]]))
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.damping_floor = 0.25
        self.stall = 40                           # iterations without a 10 % improvement of the best residual
        self.h_ig_correction = h_ig_correction
        self.initial_guess = initial_guess

    # ------------------------------------------------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------------------------------------------------
    def _prepare(self, feed):
        self.th = StageThermo(feed, h_ig_correction=self.h_ig_correction)
        self.C = self.th.n
        self.ic = self.ir = None
        for attr, comp in (('ic', self.comp_c), ('ir', self.comp_r)):
            if comp is not None:
                if comp not in self.th.names:
                    raise ValueError(f"component {comp!r} of the specification is not in the feed "
                                     f"({', '.join(self.th.names)})")
                setattr(self, attr, list(self.th.names).index(comp))
        self.P = self.P_top + self.pressure_drop * np.arange(self.N) / max(self.N - 1, 1)   # linear, top to bottom
        self.F = float(feed.fn) * 1000.0          # feed flow [mol/s] (Stream.fn is kmol/s)
        for kind, val in (self.spec_c, self.spec_r):
            if kind in ('distillate_flow', 'bottoms_flow') and not val < self.F - self.Usum:
                raise ValueError(f"{kind} must be smaller than the feed flow" +
                                 (" minus the side draws" if self.Usum else ""))
        if 'stage_temperature' in (self.spec_c[0], self.spec_r[0]):
            Tv = self.spec_c[1] if self.spec_c[0] == 'stage_temperature' else self.spec_r[1]
            Tb = sorted(float(self.th.eng.bubble_T(self.P_top, e).T) for e in np.eye(self.C))
            if not Tv < Tb[-1]:
                raise ValueError(f"stage_temperature {Tv:g} K is above the boiling point of the heaviest component "
                                 f"at {self.P_top:g} bar ({Tb[-1]:.2f} K)")
            if not Tb[0] < Tv:
                # a minimum-boiling azeotrope can have a stage colder than the lightest pure
                # component, so this is not an error; the specification may then have two solutions
                warnings.warn(f"stage_temperature {Tv:g} K is below the boiling point of the lightest component at "
                              f"{self.P_top:g} bar ({Tb[0]:.2f} K): only a minimum-boiling azeotrope can reach it",
                              RuntimeWarning)
            if 0.0 < min(Tv - Tb[0], Tb[-1] - Tv) < 0.05:
                warnings.warn("stage_temperature is within 0.05 K of a pure-component boiling point: the temperature "
                              "barely changes with composition there and the specification is ill-conditioned",
                              RuntimeWarning)
        zf = np.asarray(feed.z, float)
        kc, vc = self.spec_c
        kr, vr = self.spec_r
        if kc == 'distillate_fraction' and kr == 'bottoms_flow':
            xmax = self.F * zf[self.ic] / (self.F - self.Usum - vr)
            if vc >= xmax:
                raise ValueError(f"distillate_fraction {vc:g} cannot be reached: with this bottoms flow the "
                                 f"distillate carries at most {min(xmax, 1.0):.4g} of {self.comp_c}")
        if kc == 'distillate_recovery' and kr == 'bottoms_flow' and vc * self.F * zf[self.ic] >= self.F - self.Usum - vr:
            raise ValueError(f"distillate_recovery {vc:g} cannot be reached: the distillate flow is only "
                             f"{self.F - self.Usum - vr:g} mol/s")
        if kc == 'distillate_flow' and kr == 'bottoms_recovery' and vr * self.F * zf[self.ir] >= self.F - self.Usum - vc:
            raise ValueError(f"bottoms_recovery {vr:g} cannot be reached: the bottoms flow is only "
                             f"{self.F - self.Usum - vc:g} mol/s")
        self.sd = np.zeros(self.N)               # side-draw flow of each stage [mol/s]
        for k, fl in self.side:
            self.sd[k] = fl
        self.f = np.zeros((self.N, self.C))
        self.fH = np.zeros(self.N)               # feed enthalpy flow [W]
        jf = self.feed_stage - 1
        self.jf = jf
        self.f[jf] = self.F * np.asarray(feed.z, float)
        self.fH[jf] = self.F * self._feed_enthalpy(feed)
        self.feed = feed
        self.Ts = 10.0                           # temperature scale of a temperature specification [K]
        self.hs = 3.0e4                          # energy scale [J/mol] (order of a latent heat)

    def _feed_enthalpy(self, feed) -> float:
        """Molar enthalpy of the feed [J/mol] through the same functions as the stages (so that an ideal-gas
        correction applies to the feed too). Equal to ``feed.props.H_total_mix`` without a correction."""
        p, th = feed.props, self.th
        T, P = float(feed.T), float(feed.P)
        z = np.asarray(feed.z, float)
        if str(p.phase) == 'liquid':
            h = th.h_liquid(T, P, z)
        elif str(p.phase) == 'vapor':
            h = th.h_vapor(T, P, z)
        else:
            beta = float(p.V_frac)
            h = beta * th.h_vapor(T, P, np.asarray(p.yi, float)) + (1.0 - beta) * th.h_liquid(
                T, P, np.asarray(p.xi, float))
        if self.h_ig_correction is None and abs(h - float(p.H_total_mix)) > 1e-6 * max(1.0, abs(h)):
            warnings.warn(f"feed enthalpy from the stage functions ({h:.3f}) differs from the stream value "
                          f"({float(p.H_total_mix):.3f}) J/mol", RuntimeWarning)
        return h

    # ------------------------------------------------------------------------------------------------------------
    # unknowns: block j = [ln l_i (C), ln w_i (C), T]; w = vapor flows, or the vapor fractions of the condenser
    # ------------------------------------------------------------------------------------------------------------
    def _split(self, u):
        N, C = self.N, self.C
        U = u[:N * (2 * C + 1)].reshape(N, 2 * C + 1)
        return U[:, :C], U[:, C:2 * C], U[:, 2 * C]

    def _liq(self, j, lnl, T):
        """(ln phi_L, h_L) of stage j."""
        l = np.exp(lnl)
        return self.th.phase(T, self.P[j], l / l.sum(), False)

    def _vap(self, j, lnw, T):
        """(ln phi_V, h_V) of stage j (the condenser needs no vapor enthalpy)."""
        w = np.exp(lnw)
        return self.th.phase(T, self.P[j], w / w.sum(), True, want_h=j > 0)

    def _thermo_all(self, u):
        """Thermodynamics of every stage: (ln K, h_L, h_V, ln phi_L, ln phi_V). The last two let the Jacobian
        re-evaluate one phase only when only that phase's composition is perturbed."""
        lnl, lnw, T = self._split(u)
        lpL = np.zeros((self.N, self.C))
        lpV = np.zeros((self.N, self.C))
        hL = np.zeros(self.N)
        hV = np.zeros(self.N)
        for j in range(self.N):
            lpL[j], hL[j] = self._liq(j, lnl[j], T[j])
            lpV[j], h = self._vap(j, lnw[j], T[j])
            hV[j] = h if j > 0 else 0.0
        return lpL - lpV, hL, hV, lpL, lpV

    def _residual(self, u, th):
        N, C = self.N, self.C
        lnl, lnw, T = self._split(u)
        lnK, hL, hV = th[:3]
        l = np.exp(lnl)
        L = l.sum(axis=1)
        w = np.exp(lnw)
        v = w.copy()
        v[0] = 0.0
        V = v.sum(axis=1)
        phi = u[-1]                               # distillate fraction of the condensate
        F = np.zeros((N, 2 * C + 1))
        Fs, Es = self.F, self.F * self.hs
        # condenser (stage 0): all the vapor of stage 1 is condensed; incipient vapor in equilibrium; sum y = 1
        F[0, :C] = (v[1] - l[0]) / Fs
        F[0, C:2 * C] = lnw[0] - (lnl[0] - np.log(L[0])) - lnK[0]
        F[0, 2 * C] = w[0].sum() - 1.0
        for j in range(1, N):
            lin = (1.0 - phi) * l[0] if j == 1 else l[j - 1]
            vin = v[j + 1] if j < N - 1 else 0.0
            F[j, :C] = (lin + vin + self.f[j] - l[j] * (1.0 + self.sd[j] / L[j]) - v[j]) / Fs
            F[j, C:2 * C] = (lnw[j] - np.log(V[j])) - (lnl[j] - np.log(L[j])) - lnK[j]
            if j < N - 1:
                Hin_l = (1.0 - phi) * L[0] * hL[0] if j == 1 else L[j - 1] * hL[j - 1]
                Hin_v = V[j + 1] * hV[j + 1]
                F[j, 2 * C] = (Hin_l + Hin_v + self.fH[j] - (L[j] + self.sd[j]) * hL[j] - V[j] * hV[j]) / Es
            else:                                 # reboiler: its energy balance gives Qr, the specification goes here
                kind, val = self.spec_r
                if kind == 'bottoms_flow':
                    F[j, 2 * C] = (L[j] - val) / Fs
                elif kind == 'boilup_ratio':
                    F[j, 2 * C] = (V[j] - val * L[j]) / Fs
                elif kind == 'bottoms_recovery':
                    F[j, 2 * C] = (l[j, self.ir] - val * self.f[:, self.ir].sum()) / Fs
                elif kind == 'stage_temperature':
                    F[j, 2 * C] = (T[self.stage_T] - val) / self.Ts
                else:                             # reboiler_duty [kW]
                    Qr = L[j] * hL[j] + V[j] * hV[j] - L[j - 1] * hL[j - 1] - self.fH[j]
                    F[j, 2 * C] = (Qr - val * 1000.0) / Es
        kind, val = self.spec_c
        if kind == 'reflux_ratio':
            g = phi - 1.0 / (1.0 + val)
        elif kind == 'distillate_flow':
            g = (phi * L[0] - val) / Fs
        elif kind == 'distillate_fraction':       # total condenser: the distillate has the condensate composition
            g = l[0, self.ic] / L[0] - val
        elif kind == 'distillate_recovery':
            g = (phi * l[0, self.ic] - val * self.f[:, self.ic].sum()) / Fs
        elif kind == 'stage_temperature':
            g = (T[self.stage_T] - val) / self.Ts
        else:                                     # condenser_duty [kW]
            g = ((V[1] * hV[1] - L[0] * hL[0]) - val * 1000.0) / Es
        return np.append(F.ravel(), g)

    def _jacobian(self, u, th, F0):
        """Finite-difference Jacobian with stage coloring: stage j only couples to j-1, j, j+1. The last unknown
        (distillate fraction) and the last equation (condenser-side specification) border the banded matrix: the
        specification depends on stages 1 and 2 (condenser and its vapor) only."""
        N, C = self.N, self.C
        nb = 2 * C + 1
        n = N * nb
        J = np.zeros((n + 1, n + 1))
        lnK0, hL0, hV0, lpL0, lpV0 = th
        for k in range(nb):
            dk = 1e-6 if k < 2 * C else 1e-5
            for color in range(3):
                up = u.copy()
                blk = up[:n].reshape(N, nb)
                stages = list(range(color, N, 3))
                for j in stages:
                    blk[j, k] += dk
                hL, hV = hL0.copy(), hV0.copy()
                lpL, lpV = lpL0.copy(), lpV0.copy()
                lnl, lnw, T = self._split(up)
                for j in stages:
                    if k < C or k == 2 * C:        # liquid composition or temperature changed
                        lpL[j], hL[j] = self._liq(j, lnl[j], T[j])
                    if k >= C:                     # vapor composition or temperature changed
                        lpV[j], h = self._vap(j, lnw[j], T[j])
                        hV[j] = h if j > 0 else 0.0
                Fp = self._residual(up, (lpL - lpV, hL, hV))
                dF = (Fp - F0) / dk
                for j in stages:
                    r0, r1 = max(j - 1, 0), min(j + 2, N)
                    J[r0 * nb:r1 * nb, j * nb + k] = dF[r0 * nb:r1 * nb]
                    if j <= 1:
                        J[n, j * nb + k] = dF[n]
        up = u.copy()
        dphi = 1e-7
        up[n] += dphi
        J[:, n] = (self._residual(up, th) - F0) / dphi
        # a temperature specification is linear in the stage temperature: its row is known exactly
        cT = self.stage_T * nb + 2 * C if self.stage_T is not None else None
        if self.spec_c[0] == 'stage_temperature':
            J[n, :] = 0.0
            J[n, cT] = 1.0 / self.Ts
        if self.spec_r[0] == 'stage_temperature':
            rr = (N - 1) * nb + 2 * C
            J[rr, :] = 0.0
            J[rr, cT] = 1.0 / self.Ts
        return J

    # ------------------------------------------------------------------------------------------------------------
    # initial estimate
    # ------------------------------------------------------------------------------------------------------------
    def _bubble_wilson(self, P, x):
        """Bubble point of liquid x from Wilson's K-values: monotone in T, so it always has one root. A rough
        estimate (a few percent off for water), used to start and to check the accurate iteration."""
        eng = self.th.eng
        x = np.asarray(x, float)
        f = lambda T: float(np.log(max(float((eng._wilson(T, P) * x).sum()), 1e-300)))
        lo, hi = 60.0, 1.3 * float(eng.k.Tc.max())
        if f(lo) >= 0.0:
            T = lo
        elif f(hi) <= 0.0:
            T = hi
        else:
            T = float(brentq(f, lo, hi, xtol=1e-8, maxiter=100))
        K = np.asarray(eng._wilson(T, P), float) * x
        return T, K / K.sum()

    def _bubble_newton(self, P, x, T, y, Tw):
        """Newton iteration in T with the vapor composition by successive substitution (None if it fails or ends
        farther than 30 % from the Wilson estimate, which is a spurious root)."""
        th = self.th
        try:
            for _ in range(60):
                lpl = th.phase(T, P, x, False, want_h=False)[0]
                lpv = th.phase(T, P, y, True, want_h=False)[0]
                Kx = np.exp(lpl - lpv) * x
                g = float(np.log(Kx.sum()))
                dT = 1e-4
                lpl2 = th.phase(T + dT, P, x, False, want_h=False)[0]
                lpv2 = th.phase(T + dT, P, y, True, want_h=False)[0]
                g2 = float(np.log((np.exp(lpl2 - lpv2) * x).sum()))
                slope = (g2 - g) / dT
                ynew = Kx / Kx.sum()
                if abs(g) < 1e-12 and np.abs(ynew - y).max() < 1e-11:
                    return (T, ynew) if abs(T / Tw - 1.0) < 0.30 else None
                y = ynew
                if slope < 1e-8:
                    return None
                T -= float(np.clip(g / slope, -25.0, 25.0))
                if not 50.0 < T < 2000.0:
                    return None
        except (FloatingPointError, ValueError, ZeroDivisionError):
            return None
        return None

    def _bubble(self, P, x, T0, y0=None):
        """Bubble point (T, y) of liquid x at pressure P for the initial estimate. A Newton iteration in T with the
        vapor composition updated by successive substitution, warm-started from a neighbouring stage; it is much
        cheaper than the general saturation solver, which scans temperatures first. Order of attempts: that
        iteration from the neighbour, the same from Wilson's estimate, the general solver if it reports a bubble
        point, and finally Wilson's estimate itself (the general solver finds no crossing for some water-rich
        liquids with a cubic EOS, and the estimate must never fail)."""
        x = np.asarray(x, float)
        Tw, yw = self._bubble_wilson(P, x)
        y = x.copy() if y0 is None else np.asarray(y0, float)
        res = self._bubble_newton(P, x, float(T0), y, Tw)
        if res is None:
            res = self._bubble_newton(P, x, Tw, yw, Tw)
        if res is not None:
            return res
        sat = self.th.eng.bubble_T(P, x)
        if (sat.status == 'ok' and np.isfinite(sat.T) and np.size(sat.w) == self.C
                and abs(float(sat.T) / Tw - 1.0) < 0.30):
            return float(sat.T), np.asarray(sat.w, float) / np.sum(sat.w)
        return Tw, yw

    def _initial(self, profile='feed'):
        N, C, F = self.N, self.C, self.F
        z = self.f.sum(axis=0) / F
        zs = np.clip(z, 1e-12, None)
        K = np.exp(self.th.ln_K(self.feed.T, self.P_top, zs / zs.sum(), zs / zs.sum()))
        kc, vc = self.spec_c
        kr, vr = self.spec_r
        if kc == 'distillate_flow':
            Dm = vc
        elif kr == 'bottoms_flow':
            Dm = F - vr - self.Usum
        else:                                     # the split is unknown: components more volatile than 1 go overhead
            Dm = float(np.clip(F * z[K >= 1.0].sum(), 0.05 * F, 0.95 * F - self.Usum))
        Bm = F - Dm - self.Usum
        R = vc if kc == 'reflux_ratio' else 3.0
        # sharp split by volatility at the feed (lightest components to the distillate)
        order = np.argsort(-K)
        xD = np.full(C, 1e-3 / max(C - 1, 1))
        left = Dm
        for i in order:
            take = min(F * z[i], left)
            xD[i] = max(take / Dm, 1e-3 / max(C, 1))
            left -= take
        xD /= xD.sum()
        if self.Usum > 0.0:                       # the heaviest components go to the bottoms, the middle ones to the draws
            xB = np.full(C, 1e-3 / max(C - 1, 1))
            left = Bm
            for i in order[::-1]:
                take = min(F * z[i], left)
                xB[i] = max(take / Bm, 1e-3 / max(C, 1))
                left -= take
        else:
            xB = np.clip((F * z - Dm * xD) / Bm, 1e-3 / max(C, 1), None)
        xB /= xB.sum()
        q = 1.0 - float(self.feed.V_frac)
        Lr, Vr = R * Dm, (R + 1.0) * Dm
        eng = self.th.eng
        lnl = np.zeros((N, C)); lnw = np.zeros((N, C)); T = np.zeros(N)
        xs = np.zeros((N, C)); ys = np.zeros((N, C))
        for j in range(N):
            # liquid composition profile. 'feed': geometric interpolation from the distillate to the feed composition
            # at the feed stage and from there to the bottoms. 'ends': directly between the two products. Neither
            # is better everywhere: 'feed' keeps the middle of non-ideal columns near the feed (water-rich liquids in
            # the middle of an acetone-water-alcohol column have bubble points 30 K off and Newton stuck there), while
            # 'ends' suits columns whose middle is much lighter or heavier than the feed (wide petroleum cuts).
            zz = zs / zs.sum()
            if profile == 'ends':
                a = j / (N - 1)
                xj = np.exp((1 - a) * np.log(xD) + a * np.log(xB))
            elif j <= self.jf:
                a = j / max(self.jf, 1)
                xj = np.exp((1 - a) * np.log(xD) + a * np.log(zz))
            else:
                a = (j - self.jf) / max(N - 1 - self.jf, 1)
                xj = np.exp((1 - a) * np.log(zz) + a * np.log(xB))
            xs[j] = xj / xj.sum()
        Ls = np.zeros(N); Vs = np.zeros(N)
        for j in range(N):
            Ls[j] = (Lr if j < self.jf else Lr + q * F) - float(self.sd[:j + 1].sum())
            Vs[j] = 0.0 if j == 0 else (Vr if j <= self.jf else Vr - (1 - q) * F)
        Ls[0] = Vr                              # total condensate
        Ls[N - 1] = Bm
        # constant molar overflow can give an empty or negative section (vapor feed with R + 1 close to F / D, draws
        # that take most of the liquid): keep every flow positive so that the logarithms exist
        Vs[1:] = np.maximum(Vs[1:], 0.05 * Vr)
        Ls[1:N - 1] = np.maximum(Ls[1:N - 1], 0.05 * Vr)
        Tg, yg = float(self.feed.T), None
        for j in range(N):
            Tj, yj = self._bubble(self.P[j], xs[j], Tg, yg)
            T[j], ys[j] = Tj, yj
            Tg, yg = Tj, yj
        for j in range(N):
            lnl[j] = np.log(Ls[j] * xs[j])
            lnw[j] = np.log(ys[j]) if j == 0 else np.log(Vs[j] * ys[j])
        # the condensate has the composition of the vapor of stage 1
        x0 = ys[1]
        lnl[0] = np.log(Vs[1] * x0)
        T[0], y0 = self._bubble(self.P[0], x0, T[1], ys[1])
        lnw[0] = np.log(y0)
        U = np.zeros((N, 2 * C + 1))
        U[:, :C], U[:, C:2 * C], U[:, 2 * C] = lnl, lnw, T
        return np.append(U.ravel(), 1.0 / (1.0 + R))

    # ------------------------------------------------------------------------------------------------------------
    # solve
    # ------------------------------------------------------------------------------------------------------------
    def solve(self, feed) -> ColumnResult:
        self._prepare(feed)
        fallback = self.spec_c[0] != 'reflux_ratio' or self.spec_r[0] != 'bottoms_flow'
        notes = []
        method = 'newton'
        quiet = fallback or self.Usum > 0.0
        if self.initial_guess is not None:
            u, th, nF, it, converged = self._newton(np.asarray(self.initial_guess['u'], float).copy(), quiet=quiet)
        else:
            it = 0
            best = None
            for profile in ('feed', 'ends'):      # second start only if Newton fails from the first
                u, th, nF, it1, converged = self._newton(self._initial(profile), quiet=quiet)
                it += it1
                if converged:
                    if profile == 'ends':
                        notes.append("Newton converged from the second initial estimate (product-to-product profile)")
                    break
                if best is None or nF < best[2]:
                    best = (u, th, nF, profile)
            if not converged and best is not None:
                # some columns creep towards the solution (residual falling by less than 10 % in 40 iterations):
                # one patient pass from the initial estimate whose attempt got closer, before the continuation methods
                saved = (self.stall, self.max_iter, self.damping_floor)
                self.stall, self.max_iter, self.damping_floor = (max(self.stall, 250), max(self.max_iter, 500),
                                                                 min(self.damping_floor, 0.02))
                try:
                    u2, th2, nF2, it2, conv2 = self._newton(self._initial(best[3]), quiet=quiet)
                finally:
                    self.stall, self.max_iter, self.damping_floor = saved
                it += it2
                if conv2:
                    u, th, nF, converged = u2, th2, nF2, True
                    notes.append("Newton converged only in a patient pass (long stall window, small damping floor)")
        if not converged and self.Usum > 0.0:
            ramp = self._ramp_draws()
            if ramp is not None:
                u, th, nF, it2, converged = ramp
                it += it2
                method = 'draw continuation'
                msg = ("plain Newton did not converge with the side draws; the solution comes from a continuation "
                       "in the draw flows (from the column without draws)")
                notes.append(msg)
                warnings.warn(msg, RuntimeWarning)
            else:
                warnings.warn("column Newton stalled: the residual stopped decreasing", RuntimeWarning)
        if not converged and not fallback and self.initial_guess is None:
            ramp = self._ramp_bottoms()
            if ramp is not None:
                u, th, nF, it2, converged = ramp
                it += it2
                method = 'bottoms continuation' if method == 'newton' else method + ' + bottoms continuation'
                msg = ("plain Newton did not converge for this bottoms flow; the solution comes from a continuation "
                       "in the bottoms flow (from a split for which Newton converges)")
                notes.append(msg)
                warnings.warn(msg, RuntimeWarning)
        if not converged and fallback:
            hom = self._homotopy()
            if hom is not None:
                u, th, nF, it2, converged = hom
                it += it2
                method = 'homotopy' if method == 'newton' else method + ' + homotopy'
                msg = ("plain Newton did not converge with these specifications; the solution comes from the "
                       "continuation (homotopy) from reflux ratio + bottoms flow")
                notes.append(msg)
                warnings.warn(msg, RuntimeWarning)
        if converged and getattr(self, '_floor_accepted', False):
            notes.append(f"converged at the numerical floor: scaled residual {nF:.2e} (tolerance {self.tol:.0e}), "
                         "no further improvement with trace flows")
        if not converged:
            warnings.warn(f"column did not converge: max scaled residual {nF:.3e} after {it} iterations",
                          RuntimeWarning)
            notes.append(f"not converged: max scaled residual {nF:.3e} after {it} iterations")
        res = self._result(u, th, converged, it, nF)
        res.method_used = method
        res.notes = notes + res.notes
        return res

    def _spec_value(self, u, th, kind):
        """Current value of a specification kind at the point u (same units as the user value)."""
        N = self.N
        lnl, lnw, T = self._split(u)
        lnK, hL, hV = th[:3]
        L = np.exp(lnl).sum(axis=1)
        w = np.exp(lnw)
        w[0] = 0.0
        V = w.sum(axis=1)
        phi = u[-1]
        if kind == 'reflux_ratio':
            return (1.0 - phi) / phi
        if kind == 'distillate_flow':
            return phi * L[0]
        if kind == 'distillate_fraction':
            return np.exp(lnl[0, self.ic]) / L[0]
        if kind == 'stage_temperature':
            return T[self.stage_T]
        if kind == 'distillate_recovery':
            return phi * np.exp(lnl[0, self.ic]) / self.f[:, self.ic].sum()
        if kind == 'bottoms_recovery':
            return np.exp(lnl[N - 1, self.ir]) / self.f[:, self.ir].sum()
        if kind == 'condenser_duty':
            return (V[1] * hV[1] - L[0] * hL[0]) / 1000.0
        if kind == 'bottoms_flow':
            return L[N - 1]
        if kind == 'boilup_ratio':
            return V[N - 1] / L[N - 1]
        return (L[N - 1] * hL[N - 1] + V[N - 1] * hV[N - 1] - L[N - 2] * hL[N - 2] - self.fH[N - 1]) / 1000.0

    def _ramp_draws(self):
        """Continuation in the side-draw flows: solve the column without draws (same specifications), then raise all
        the draws together from 0 to their values with an adaptive step, warm starting each step. Used when plain
        Newton fails from the initial estimate with side draws (the estimate cannot know where the draws take
        their liquid from). Returns (u, th, nF, it, ok) or None."""
        target, Ut, spec_r = self.sd.copy(), self.Usum, self.spec_r
        by_bottoms = spec_r[0] == 'bottoms_flow'

        def at(a):
            # the draws take liquid from the bottoms: with a bottoms-flow specification the distillate stays fixed
            self.sd, self.Usum = target * a, Ut * a
            if by_bottoms:
                self.spec_r = ('bottoms_flow', spec_r[1] + Ut * (1.0 - a))

        try:
            at(0.0)
            for profile in ('feed', 'ends'):
                u, th, nF, it, ok = self._newton(self._initial(profile), quiet=True)
                if ok:
                    break
            if not ok:
                return None
            a, da = 0.0, 0.5
            while a < 1.0 - 1e-12:
                an = min(1.0, a + da)
                at(an)
                un, thn, nFn, it2, ok = self._newton(u, quiet=True, tol=self.tol if an >= 1.0 else 1e-6)
                it += it2
                if ok:
                    u, th, nF, a = un, thn, nFn, an
                    da = min(1.0, 2.0 * da)
                else:
                    da *= 0.5
                    if da < 1.0 / 64.0:
                        return None
            return u, th, nF, it, True
        except Exception:
            return None
        finally:
            self.sd, self.Usum, self.spec_r = target, Ut, spec_r

    def _ramp_bottoms(self):
        """Continuation in the bottoms flow (reflux ratio fixed): find a bottoms flow close to the requested one for
        which plain Newton converges from the initial estimate (1.5, 2, 0.75 and 0.5 times the requested value), then
        move it to the requested value with an adaptive step, warm starting each step. A split that asks for much
        less than the natural cut of a wide-boiling feed (bottoms smaller than its heavy cuts) can be out of reach of
        Newton from the initial estimate while the solution exists and varies smoothly with the split. Returns
        (u, th, nF, it, ok) or None."""
        target = self.spec_r
        Bt = float(target[1])
        saved_iter = self.max_iter
        try:
            for factor in (1.5, 2.0, 0.75, 0.5):
                B0 = min(max(Bt * factor, 0.02 * self.F), 0.98 * self.F)
                if abs(B0 - Bt) < 1e-6 * self.F:
                    continue
                self.spec_r = ('bottoms_flow', B0)
                self.max_iter = min(saved_iter, 100)
                for profile in ('feed', 'ends'):
                    u, th, nF, it, ok = self._newton(self._initial(profile), quiet=True)
                    if ok:
                        break
                if ok:
                    break
            else:
                return None
            self.max_iter = saved_iter
            a, da = 0.0, 0.5
            while a < 1.0 - 1e-12:
                an = min(1.0, a + da)
                self.spec_r = ('bottoms_flow', B0 + an * (Bt - B0))
                un, thn, nFn, it2, ok = self._newton(u, quiet=True, tol=self.tol if an >= 1.0 else 1e-6)
                it += it2
                if ok:
                    u, th, nF, a = un, thn, nFn, an
                    da = min(1.0, 2.0 * da)
                else:
                    da *= 0.5
                    if da < 1.0 / 64.0:
                        return None
            return u, th, nF, it, True
        except Exception:
            return None
        finally:
            self.spec_r, self.max_iter = target, saved_iter

    def _homotopy(self):
        """Continuation in the specifications, started from either initial profile (see ``_initial``)."""
        for profile in ('feed', 'ends'):
            res = self._homotopy_from(profile)
            if res is not None:
                return res
        return None

    def _homotopy_from(self, profile):
        """Fallback when plain Newton fails: solve an easy column (reflux ratio + bottoms flow), then move the two
        specifications linearly to their requested values with an adaptive step (halved when a step fails, doubled
        when it succeeds), warm starting each step. Intermediate steps use a loose tolerance (1e-6, about what DWSIM
        uses); the last one uses the requested tolerance."""
        target_c, target_r = self.spec_c, self.spec_r
        try:
            u = self._initial(profile)
            n = self.N * (2 * self.C + 1)
            R0 = (1.0 - u[-1]) / u[-1]
            Bm = float(np.exp(u[:n].reshape(self.N, -1)[self.N - 1, :self.C]).sum())
            if target_r[0] == 'boilup_ratio':
                # constant molar overflow: D = F (BR + beta) / (R + 1 + BR) with R = target reflux when it is given
                beta = float(self.feed.V_frac)
                Rt = target_c[1] if target_c[0] == 'reflux_ratio' else R0
                Dm = self.F * (target_r[1] + beta) / (Rt + 1.0 + target_r[1])
                if 0.0 < Dm < self.F:
                    Bm = self.F - Dm
            self.spec_c, self.spec_r = ('reflux_ratio', R0), ('bottoms_flow', Bm)
            u, th, nF, it, ok = self._newton(u, quiet=True)
            if not ok:                      # the easy column itself can be out of reach: continuation in the bottoms flow
                ramp = self._ramp_bottoms()
                if ramp is None:
                    return None
                u, th, nF, it, ok = ramp
            c0 = self._spec_value(u, th, target_c[0])
            r0 = self._spec_value(u, th, target_r[0])
            a, da = 0.0, 0.5
            while a < 1.0 - 1e-12:
                an = min(1.0, a + da)
                self.spec_c = (target_c[0], c0 + an * (target_c[1] - c0))
                self.spec_r = (target_r[0], r0 + an * (target_r[1] - r0))
                un, thn, nFn, it2, ok = self._newton(u, quiet=True, tol=self.tol if an >= 1.0 else 1e-6)
                it += it2
                if ok:
                    u, th, nF, a = un, thn, nFn, an
                    da = min(1.0, 2.0 * da)
                else:
                    da *= 0.5
                    if da < 1.0 / 64.0:
                        return None
            return u, th, nF, it, True
        except Exception:
            return None
        finally:
            self.spec_c, self.spec_r = target_c, target_r

    def _newton(self, u, quiet: bool = False, tol: float | None = None):
        """Damped Newton. The step is first limited (logs of flows <= 3, T <= 15 K, distillate fraction inside (0, 1)).
        Then a backtracking line search on ||F||^2 runs down to a damping floor (Perry's, Sec. 13: factors much below
        0.25 slow or prevent convergence); when no step above the floor reduces the residual, the floor step is
        accepted anyway as long as the residual does not blow up (non-monotone), and the best point seen is kept. The
        iteration stops when the best residual has not improved for ``stall`` iterations."""
        N, C = self.N, self.C
        tol = self.tol if tol is None else tol
        nb = 2 * C + 1
        n = N * nb
        th = self._thermo_all(u)
        F0 = self._residual(u, th)
        best = (float(np.max(np.abs(F0))), u, th)
        since_best = 0
        stall = self.stall
        it = 0
        converged = False
        for it in range(1, self.max_iter + 1):
            nF = np.max(np.abs(F0))
            if nF < tol:
                converged = True
                it -= 1
                break
            J = self._jacobian(u, th, F0)
            try:
                du = np.linalg.solve(J, -F0)
            except np.linalg.LinAlgError:
                du = np.linalg.lstsq(J, -F0, rcond=None)[0]
            D = du[:n].reshape(N, nb)
            # the distillate fraction is also clipped on its own (inside (0, 1), |step| <= 0.25) instead of scaling
            # the whole step, for the same reason as the flows below
            du = du.copy()
            du[n] = np.clip(du[n], max(-0.25, -0.9 * u[n]), min(0.25, 0.9 * (1.0 - u[n])))
            # per-variable limits instead of one global scale: a trace flow that asks for a huge change in its log must
            # not shrink the step of the other variables (ln flows within +-3, T within +-15 K)
            Dv = du[:n].reshape(N, nb)
            Dv[:, :2 * C] = np.clip(Dv[:, :2 * C], -3.0, 3.0)
            Dv[:, 2 * C] = np.clip(Dv[:, 2 * C], -15.0, 15.0)
            f0 = float(F0 @ F0)
            ok = False
            # the usual damping floor first; if even its step would blow the residual up, one more pass with a much
            # lower floor (a very small step is still a descent direction) before giving up
            for s_floor in ((self.damping_floor, 0.02) if self.damping_floor > 0.02 else (self.damping_floor,)):
                s = 1.0
                while True:
                    un = u + s * du
                    try:
                        thn = self._thermo_all(un)
                        Fn = self._residual(un, thn)
                        fn = float(Fn @ Fn)
                    except Exception:
                        fn = np.inf
                    if np.isfinite(fn) and fn < f0 * (1.0 - 1e-4 * s) + 1e-300:
                        ok = True
                        break
                    if s <= s_floor * 1.0000001:
                        break
                    s = max(0.5 * s, s_floor)
                if ok or (np.isfinite(fn) and fn < 100.0 * f0):
                    break
            if not ok:
                # non-monotone acceptance of the floor step, unless the residual would blow up
                if not (np.isfinite(fn) and fn < 100.0 * f0):
                    if not quiet and float(np.max(np.abs(F0))) >= 1e-7:
                        warnings.warn("column line search failed: the Newton step does not reduce the residual",
                                      RuntimeWarning)
                    break
            u, th, F0 = un, thn, Fn
            nFn = float(np.max(np.abs(F0)))
            if nFn < 0.9 * best[0]:
                best = (nFn, u, th)
                since_best = 0
            else:
                since_best += 1
                if since_best >= stall:
                    if not quiet:
                        warnings.warn("column Newton stalled: the residual stopped decreasing", RuntimeWarning)
                    break
        else:
            it = self.max_iter
        nF = float(np.max(np.abs(F0)))
        if not converged and best[0] < nF:
            nF, u, th = best                      # the best point seen, which the floor below is judged on
        if not converged and nF < tol:
            converged = True
        # numerical floor: with trace components (1e-12 mol/s) the scaled residual can stop at ~1e-8 because of rounding
        # while the step no longer improves it; that is far below the tolerance of DWSIM (1e-6 and looser)
        self._floor_accepted = False
        if not converged and nF < max(tol, 1e-7):
            converged = True
            self._floor_accepted = True
        return u, th, nF, it, converged

    # ------------------------------------------------------------------------------------------------------------
    def _result(self, u, th, converged, iterations, nF):
        N, C = self.N, self.C
        lnl, lnw, T = self._split(u)
        lnK, hL, hV = th[:3]
        l = np.exp(lnl)
        L = l.sum(axis=1)
        w = np.exp(lnw)
        v = w.copy(); v[0] = 0.0
        V = v.sum(axis=1)
        x = l / L[:, None]
        y = np.zeros((N, C))
        y[0] = x[0]                              # total condenser: the vapor is the condensate
        y[1:] = v[1:] / V[1:, None]
        phi = float(u[-1])
        D = phi * L[0]
        Lout = L.copy()
        Lout[0] = (1.0 - phi) * L[0]             # reflux
        Qc = (V[1] * hV[1] - L[0] * hL[0]) / 1000.0
        Qr = (L[N - 1] * hL[N - 1] + V[N - 1] * hV[N - 1] - L[N - 2] * hL[N - 2] - self.fH[N - 1]) / 1000.0
        B = L[N - 1]
        Hf = float(self.fH.sum())
        err = (Hf + Qr * 1000.0 - Qc * 1000.0 - D * hL[0] - B * hL[N - 1]
               - float((self.sd * hL).sum())) / 1000.0
        names = self.th.names
        dist = bott = None
        try:
            dist = self.feed.at(T=float(T[0]), P=float(self.P[0]), fn=float(D) / 1000.0,
                                comp_mol={n: float(x[0, i]) for i, n in enumerate(names)}, description='distillate')
            bott = self.feed.at(T=float(T[N - 1]), P=float(self.P[N - 1]), fn=float(B) / 1000.0,
                                comp_mol={n: float(x[N - 1, i]) for i, n in enumerate(names)}, description='bottoms')
        except Exception as exc:                  # pragma: no cover
            warnings.warn(f"product streams could not be built: {exc}", RuntimeWarning)
        side_streams = []
        for k, fl in self.side:
            try:
                side_streams.append(self.feed.at(T=float(T[k]), P=float(self.P[k]), fn=fl / 1000.0,
                                                 comp_mol={n: float(x[k, i]) for i, n in enumerate(names)},
                                                 description=f'side draw, stage {k + 1}'))
            except Exception as exc:              # pragma: no cover
                side_streams.append(None)
                warnings.warn(f"side stream of stage {k + 1} could not be built: {exc}", RuntimeWarning)
        return ColumnResult(names=names, converged=converged, iterations=iterations, residual=nF, T=T.copy(),
                            P=self.P.copy(), L=Lout, V=V, x=x, y=y, D=float(D), B=float(B), reflux_ratio=(1.0 - phi) / phi,
                            Qc_kW=float(Qc), Qr_kW=float(Qr), distillate=dist, bottoms=bott,
                            energy_balance_error_kW=float(err), boilup_ratio=float(V[N - 1] / L[N - 1]),
                            side_streams=side_streams, side_draws=[(k + 1, fl) for k, fl in self.side])