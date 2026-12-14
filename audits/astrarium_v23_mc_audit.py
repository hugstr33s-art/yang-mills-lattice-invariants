#!/usr/bin/env python3
"""
Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere = 84 Clocks) — 4D SU(3) Lattice Yang-Mills
Thermalization, Detailed-Balance & Deconfinement Transition Audit for yang_mills_lattice_suite.py.

Mounts 4D SU(3) Monte Carlo lattice observables (plaquette, Polyakov loop Re/Im/|L|, spatial Wilson
loop, local plaquette variance, and directional plaquette anisotropy) onto the 7 Spheres (84 Clocks)
of Chronostic Astrarium v2.3.0:
  - Anchors the 84-clock equilibrium baseline on thermalized confined SU(3) (beta=5.40).
  - Scores: Thermalized Confined (5.40 held-out), Critical Deconfinement (5.70), Deconfined (6.00),
    Cold-Start Thermalization Transient (5.70, n_therm=0), and a Phase-Randomized Spectral Clone Null.

Requires compiled Chronostic Astrarium v2.3.0 binaries from:
    https://github.com/hugstr33s-art/chronostic-astrarium-v2
"""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_SIBLING = os.path.abspath(os.path.join(ROOT, "..", "chronostic-astrarium-v2"))
_BIN = os.path.join(_SIBLING, "binaries", "windows-py312" if sys.platform.startswith("win") else "linux-py311")
for _p in (_BIN, _SIBLING):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import yang_mills_lattice_suite as ym
from astrarium_v2 import AstrariumV2


def run_su3_7sphere(L=4, beta=5.40, n_therm=30, n_meas=140, cold=False, seed=0):
    rg = np.random.default_rng(seed)
    if cold:
        U = np.zeros((L, L, L, L, 4, 3, 3), dtype=np.complex128)
        U[..., 0, 0] = 1.0; U[..., 1, 1] = 1.0; U[..., 2, 2] = 1.0
    else:
        U = ym.haar_random_sun((L, L, L, L, 4), 3, rg)
    for _ in range(n_therm):
        ym.compound_sweep_4d_su3(U, beta, rg, n_or=1)

    names = ("Core", "+X", "-X", "+Y", "-Y", "+Z", "-Z")
    rec = {k: np.zeros((n_meas, 4), dtype=np.float64) for k in names}
    for t in range(n_meas):
        ym.compound_sweep_4d_su3(U, beta, rg, n_or=1)
        plaq = float(ym.mean_plaquette_4d_sun(U, 3))
        P0 = U[0, :, :, :, 0].copy()
        for it in range(1, L):
            P0 = P0 @ U[it, :, :, :, 0]
        tr0 = np.trace(P0, axis1=-2, axis2=-1) / 3.0
        m0 = np.mean(tr0)

        Px = U[:, 0, :, :, 1].copy()
        for ix in range(1, L):
            Px = Px @ U[:, ix, :, :, 1]
        trx = np.trace(Px, axis1=-2, axis2=-1) / 3.0
        mx = np.mean(trx)

        Py = U[:, :, 0, :, 2].copy()
        for iy in range(1, L):
            Py = Py @ U[:, :, iy, :, 2]
        try_ = np.trace(Py, axis1=-2, axis2=-1) / 3.0
        my = np.mean(try_)

        Pz = U[:, :, :, 0, 3].copy()
        for iz in range(1, L):
            Pz = Pz @ U[:, :, :, iz, 3]
        trz = np.trace(Pz, axis1=-2, axis2=-1) / 3.0
        mz = np.mean(trz)

        rec["Core"][t] = [plaq, float(abs(m0)), float(m0.real), float(m0.imag)]
        rec["+X"][t]   = [float(abs(mx)), float(mx.real), float(mx.imag), float(np.std(np.abs(trx)))]
        rec["-X"][t]   = [float(np.mean(np.abs(tr0))), float(np.std(tr0.real)), float(np.std(tr0.imag)), plaq - float(abs(m0))]
        rec["+Y"][t]   = [float(abs(my)), float(my.real), float(my.imag), float(np.std(np.abs(try_)))]
        rec["-Y"][t]   = [float(np.abs(mx - my)), float(np.abs(my - mz)), float(np.abs(mz - mx)), plaq * float(abs(m0))]
        rec["+Z"][t]   = [float(abs(mz)), float(mz.real), float(mz.imag), float(np.std(np.abs(trz)))]
        rec["-Z"][t]   = [float(np.mean(np.abs(trx))), float(np.mean(np.abs(try_))), float(np.mean(np.abs(trz))), float(abs(m0)) - float(abs(mx))]
    return rec


def phase_clone(arr, seed=77):
    rg = np.random.default_rng(seed)
    out = np.empty_like(arr)
    n = arr.shape[0]
    for c in range(arr.shape[1]):
        F = np.fft.rfft(arr[:, c])
        ph = rg.uniform(0, 2 * np.pi, size=len(F))
        ph[0] = 0.0
        if n % 2 == 0:
            ph[-1] = 0.0
        out[:, c] = np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=n)
    return out


def main():
    t0 = time.perf_counter()
    print("=== Chronostic Astrarium v2.3.0 (84 Clocks) — 4D SU(3) Lattice Yang-Mills Audit ===")
    base_runs = [run_su3_7sphere(beta=5.40, n_therm=30, n_meas=140, seed=s) for s in (10, 11)]
    v2 = AstrariumV2()
    v2.set_baselines({n: [d[n] for d in base_runs] for n in v2.sphere_names})

    cases = [
        ("Confined_5.40_HeldOut", dict(beta=5.40, n_therm=30, n_meas=140, cold=False, seed=42)),
        ("Critical_5.70_Eq",      dict(beta=5.70, n_therm=30, n_meas=140, cold=False, seed=42)),
        ("Deconfined_6.00_Eq",    dict(beta=6.00, n_therm=30, n_meas=140, cold=False, seed=42)),
        ("ColdStart_5.70_Trans",  dict(beta=5.70, n_therm=0,  n_meas=140, cold=True,  seed=42)),
    ]
    print(f"{'Regime':24s} | {'fleet_R':>8s} | {'tau':>7s} | {'|radial|':>8s} | {'dipole':>8s} | {'nl_lock':>8s} | Verdict")
    print("-" * 108)
    for label, kw in cases:
        traj = run_su3_7sphere(**kw)
        res = v2.step(traj, label=label)
        g = res["grand_outer_shell"]
        tf = g["time_field"]
        hg = g["hepta_geometry"]
        nl = g["nonlinear_and_energy"]["max_nonlinear_lock"]
        print(f"{label:24s} | {tf['fleet_R']:8.3f} | {tf['fleet_tau']:+7.3f} | {abs(hg['radial_gradient_core_minus_sat']):8.3f} | {np.linalg.norm(hg['dipole_xyz']):8.3f} | {nl:8.3f} | {res['grand_verdict']}")
        if label == "ColdStart_5.70_Trans":
            cl = {k: phase_clone(v, seed=99) for k, v in traj.items()}
            rc = v2.step(cl, label="ColdStart_SpectralClone")
            gc = rc["grand_outer_shell"]
            tfc = gc["time_field"]; hgc = gc["hepta_geometry"]; nlc = gc["nonlinear_and_energy"]["max_nonlinear_lock"]
            print(f"{'ColdStart_SpectralClone':24s} | {tfc['fleet_R']:8.3f} | {tfc['fleet_tau']:+7.3f} | {abs(hgc['radial_gradient_core_minus_sat']):8.3f} | {np.linalg.norm(hgc['dipole_xyz']):8.3f} | {nlc:8.3f} | {rc['grand_verdict']}")
    print(f"Completed in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
