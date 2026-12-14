"""
Watchmaker v6.0.6 Zero-Parameter Monte Carlo Thermalization & Detailed-Balance Auditor
Audits 4D SU(3) compound_sweep_4d_su3 chains across beta = 5.40 (confined),
5.70 (critical deconfinement), and 6.00 (deconfined), using Watchmaker's whole clock
and SLIP coin face to detect critical slowing down and incomplete thermalization.

Usage:
    PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v606_mc_thermalization_audit.py
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yang_mills_lattice_suite as ym

try:
    import watchmaker_v60_core as wm
except ImportError as exc:
    raise SystemExit(
        "Watchmaker v6.0.6 not found on PYTHONPATH.\n"
        "Clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility and run:\n"
        "  PYTHONPATH=/path/to/watchmaker-time-irreversibility python3 audits/watchmaker_v606_mc_thermalization_audit.py"
    ) from exc


def run_su3_mc_chain(L=4, beta=5.70, n_therm=50, n_meas=140, cold=False, seed=0):
    rg = np.random.default_rng(seed)
    if cold:
        U = np.zeros((L, L, L, L, 4, 3, 3), dtype=np.complex128)
        U[..., 0, 0] = 1.0; U[..., 1, 1] = 1.0; U[..., 2, 2] = 1.0
    else:
        U = ym.haar_random_sun((L, L, L, L, 4), 3, rg)
    for _ in range(n_therm):
        ym.compound_sweep_4d_su3(U, beta, rg, n_or=1)
    obs = np.zeros((n_meas, 4), dtype=np.float64)
    for t in range(n_meas):
        ym.compound_sweep_4d_su3(U, beta, rg, n_or=1)
        plaq = float(ym.mean_plaquette_4d_sun(U, 3))
        P = U[0, :, :, :, 0].copy()
        for it in range(1, L):
            P = P @ U[it, :, :, :, 0]
        trP = np.mean(np.trace(P, axis1=-2, axis2=-1)) / 3.0
        Ps = U[:, 0, :, :, 1].copy()
        for ix in range(1, L):
            Ps = Ps @ U[:, ix, :, :, 1]
        trPs = np.mean(np.trace(Ps, axis1=-2, axis2=-1)) / 3.0
        obs[t] = [plaq, float(trP.real), float(trP.imag), float(abs(trPs))]
    return obs


def main():
    print("=== Watchmaker v6.0.6 4D SU(3) MC Thermalization & Detailed-Balance Audit ===")
    chain_cold = run_su3_mc_chain(L=4, beta=5.70, n_therm=0, n_meas=320, cold=True, seed=7)
    h = wm.scan_event_horizon(chain_cold, win=80, step=10, verbose=False)
    print(f"  [Cold-Start Horizon beta=5.70] Peak={h['peak_z']:.2f} ({h['dominant_axis']}: {h['dominant_gear']}) @ sweep={h['peak_center_t']:.1f}")

    for beta, lbl in [(5.40, "Confined_5.40"), (5.70, "Critical_5.70"), (6.00, "Deconfined_6.00")]:
        wins = [run_su3_mc_chain(L=4, beta=beta, n_therm=50, n_meas=140, cold=False, seed=100 + s) for s in range(6)]
        res = wm.watchmaker_v60_core_audit(f"YM_{lbl}", wins, verbose=False)
        sn = res["sn_inv_84"]
        print(f"  Equil {lbl:16s} | SN96: {sn['verdict']:5s} d={sn['d']:+6.2f} ({sn['ch']}) | Phase={res['phase_regime']}")


if __name__ == "__main__":
    main()
