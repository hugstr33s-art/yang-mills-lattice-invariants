#!/usr/bin/env python3
"""
Watchmaker v9.2 (God's Clock Edition) — Second-Look 4D SU(3) MC Thermalization,
Detailed-Balance, & Critical Slowing-Down Audit for yang_mills_lattice_suite.py.

Upgrades the v6.0.6 audit with Watchmaker v9.2's 8 Faces + 12 Pure-Math Pillars:
  - Cold-start thermalization Timeline Compass (TL, Chrp11) & Pillar 10 Speedometer
  - Face 6 Breathing Thermometer (face6_breath_bulk) across confined (5.40),
    critical deconfinement (5.70), and deconfined (6.00) phases
  - Face 7 Recurrence Lyapunov, Pillar 9 3-Wave Bispectrum, Face 8 Algebraic Reference
    Manifold (prepare_baseline_v86), and Unified Core Compass (whole_clock_regime_summary_v92)

Usage:
    PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v92_mc_second_look_audit.py
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yang_mills_lattice_suite as ym

try:
    import watchmaker_v92_core as wm
except ImportError as exc:
    raise SystemExit(
        "Watchmaker v9.2 not found on PYTHONPATH.\n"
        "Clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility and run:\n"
        "  PYTHONPATH=/path/to/watchmaker-time-irreversibility python3 audits/watchmaker_v92_mc_second_look_audit.py"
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
    print("=== Watchmaker v9.2 (God's Clock Edition) — Second-Look 4D SU(3) MC Thermalization Audit ===")
    chain_cold = run_su3_mc_chain(L=4, beta=5.70, n_therm=0, n_meas=320, cold=True, seed=7)
    h = wm.scan_event_horizon(chain_cold, win=80, step=10, verbose=False)
    tl_early = wm.probe_timeline_compass_v90(chain_cold[:120])["timeline_arrow"]
    ch_early = wm.probe_spectral_chirp_v90(chain_cold[:120])["spec_chirp"]
    tl_late = wm.probe_timeline_compass_v90(chain_cold[200:])["timeline_arrow"]
    ch_late = wm.probe_spectral_chirp_v90(chain_cold[200:])["spec_chirp"]
    print(
        f"  [Cold-Start Horizon beta=5.70] Peak={h['peak_z']:.2f} ({h['dominant_axis']}: {h['dominant_gear']}) "
        f"@ sweep={h['peak_center_t']:.1f}"
    )
    print(
        f"    Cold-Start Early (0..120)   : TL={tl_early:+.4f} | Chrp11={ch_early:+.4f}\n"
        f"    Cold-Start Late  (200..320) : TL={tl_late:+.4f} | Chrp11={ch_late:+.4f}"
    )

    X_map, D_map = {}, {}
    for beta, lbl in [(5.40, "Confined_5.40"), (5.70, "Critical_5.70"), (6.00, "Deconfined_6.00")]:
        wins = [run_su3_mc_chain(L=4, beta=beta, n_therm=50, n_meas=140, cold=False, seed=100 + s) for s in range(6)]
        X_map[lbl] = wins
        D_map[lbl] = np.array([wm.eval_sym116_v605(x) for x in wins], dtype=np.float64)
        res = wm.watchmaker_v60_core_audit(f"YM_{lbl}", wins, verbose=False)
        sn = res["sn_inv_84"]
        rl = np.median([wm.probe_recurrence_lyapunov_v90(x)["rec_lyap"] for x in wins])
        bp = np.median([wm.probe_resonant_bispectrum_v90(x)["bisp_im"] for x in wins])
        spnr_vals = [wm.probe_sparse_nonrecip_v91(x)["sparse_nr"] for x in wins]
        spnr_vals = [v for v in spnr_vals if v is not None]
        spnr = float(np.median(spnr_vals)) if spnr_vals else float("nan")
        tl = np.median([wm.probe_timeline_compass_v90(x)["timeline_arrow"] for x in wins])
        ch = np.median([wm.probe_spectral_chirp_v90(x)["spec_chirp"] for x in wins])
        print(
            f"  Equil {lbl:16s} | SN96:{sn['verdict']:5s} d={sn['d']:+6.2f} | F7_Lyap={rl:+.3f} "
            f"| P9_Bisp={bp:+.3f} | P12_SpNR={spnr:+.3f} | TL={tl:+.3f} | Chrp={ch:+.3f} | Phase={res['phase_regime']}"
        )

    print("\n=== Face 8 Algebraic Reference Manifold Distance: Confined_5.40 -> Critical & Deconfined ===")
    pb_conf = wm.prepare_baseline_v86(X_map["Confined_5.40"], idxs=wm.SN_INV_96)
    for lbl in ["Critical_5.70", "Deconfined_6.00"]:
        sd = wm.whole_clock_state_distance(
            pb_conf["D_base"], D_map[lbl], idxs=wm.SN_INV_96, prepared_baseline=pb_conf, query_recordings=X_map[lbl]
        )
        compass = wm.whole_clock_regime_summary_v92(sd)
        print(
            f"  Confined -> {lbl:16s} | geo={np.median(sd['geodesic_deg']):5.1f} deg "
            f"| arcsinh={np.median(sd['arcsinh_shift']):5.2f} | Brth={np.median(sd['face6_breath_bulk']):.2f} "
            f"| FA={np.median(sd['face6_flow_align']):+.3f} | Compass={compass}"
        )


if __name__ == "__main__":
    main()
