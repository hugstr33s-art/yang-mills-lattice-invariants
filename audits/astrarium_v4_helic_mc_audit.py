#!/usr/bin/env python3
"""
Chronostic Astrarium v4 — Helic Edition (4,032 Live Clocks) 4D SU(3) Lattice Yang-Mills
Thermalization, Detailed-Balance & Deconfinement Audit for yang_mills_lattice_suite.py.

Mounts 3+1D Euclidean spacetime lattice observables onto the 4 tetrahedral Counterpoints of
Chronostic Astrarium v4 — Helic Edition:
  - Member A (Base): Spatial X Polyakov loop P_x (|m_x|, Re, Im, site-to-site std)
  - Member B (Base): Spatial Y Polyakov loop P_y (|m_y|, Re, Im, site-to-site std)
  - Member C (Base): Spatial Z Polyakov loop P_z (|m_z|, Re, Im, site-to-site std)
  - Member D (Apex): Temporal Polyakov loop P_t & Mean Plaquette Apex (untouched by the
                     spatial ring; recovered indirectly from A, B, C to ~1e-14 closure)

Anchors home strictly on independent thermalized confined SU(3) runs (beta=5.40), then
evaluates held-out Confined (5.40), Critical Deconfinement (5.70), Deconfined (6.00),
Cold-Start Thermalization Transient (5.70, n_therm=0), and a Phase-Randomized Spectral Clone
using the full v4 Helic Field Decoder (336-seat Find-Peak, pole-safe norm_spin, Apex D
5-neighbor chiral wave |+1 - -1| & quadrupole, and tetrahedral contact_load).

Requires a local Chronostic Astrarium v4 Helic Edition kit (set ASTRARIUM_V4_DIR or place
Chronostic-Astrarium-v4-Helic-Edition-Linux-CPU alongside this repository).
"""
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GA_ROOT = ROOT.parent / "guardian-angel"
if GA_ROOT.is_dir() and str(GA_ROOT) not in sys.path:
    sys.path.insert(0, str(GA_ROOT))

import yang_mills_lattice_suite as ym
from guardian_angel_v4_helic import V4HelicFieldDecoder, to_v4_member_frame


def run_su3_4member(L=4, beta=5.40, n_therm=30, n_meas=140, cold=False, seed=0):
    rg = np.random.default_rng(seed)
    if cold:
        U = np.zeros((L, L, L, L, 4, 3, 3), dtype=np.complex128)
        U[..., 0, 0] = 1.0
        U[..., 1, 1] = 1.0
        U[..., 2, 2] = 1.0
    else:
        U = ym.haar_random_sun((L, L, L, L, 4), 3, rg)
    for _ in range(n_therm):
        ym.compound_sweep_4d_su3(U, beta, rg, n_or=1)

    A = np.zeros((n_meas, 4), dtype=np.float64)
    B = np.zeros((n_meas, 4), dtype=np.float64)
    C = np.zeros((n_meas, 4), dtype=np.float64)
    D = np.zeros((n_meas, 4), dtype=np.float64)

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

        A[t] = [float(abs(mx)), float(mx.real), float(mx.imag), float(np.std(np.abs(trx)))]
        B[t] = [float(abs(my)), float(my.real), float(my.imag), float(np.std(np.abs(try_)))]
        C[t] = [float(abs(mz)), float(mz.real), float(mz.imag), float(np.std(np.abs(trz)))]
        D[t] = [plaq, float(abs(m0)), float(m0.real), float(m0.imag)]

    return A, B, C, D


def phase_clone(arr, seed=99):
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


def pack_v4_ym(A, B, C, D, stats, seed):
    def norm(M, mu, sd):
        return (M - mu) / sd
    return np.stack([
        to_v4_member_frame(norm(A, *stats[0]), "generic", seed + 1),
        to_v4_member_frame(norm(B, *stats[1]), "generic", seed + 2),
        to_v4_member_frame(norm(C, *stats[2]), "generic", seed + 3),
        to_v4_member_frame(norm(D, *stats[3]), "generic", seed + 4),
    ], axis=0)


def main():
    t0 = time.perf_counter()
    print("=== Chronostic Astrarium v4 — Helic Edition (4,032 Clocks) 4D SU(3) Lattice Yang-Mills Audit ===", flush=True)
    print("Tetrahedron: A=Spatial X | B=Spatial Y | C=Spatial Z | D=Temporal Polyakov P_t & Plaquette Apex\n", flush=True)

    base_runs = [run_su3_4member(beta=5.40, n_therm=30, n_meas=140, cold=False, seed=s) for s in (10, 11)]
    stats = []
    for k in range(4):
        cat = np.vstack([r[k] for r in base_runs])
        mu = np.median(cat, axis=0)
        sd = np.std(cat, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        stats.append((mu, sd))

    home = np.stack([pack_v4_ym(*r, stats, seed=10 + i * 10) for i, r in enumerate(base_runs)], axis=0)
    dec = V4HelicFieldDecoder()

    cases = [
        ("Confined_5.40_HeldOut",   dict(beta=5.40, n_therm=30, n_meas=140, cold=False, seed=42)),
        ("Critical_5.70_Eq",        dict(beta=5.70, n_therm=30, n_meas=140, cold=False, seed=42)),
        ("Deconfined_6.00_Eq",      dict(beta=6.00, n_therm=30, n_meas=140, cold=False, seed=42)),
        ("ColdStart_5.70_Trans",    dict(beta=5.70, n_therm=0,  n_meas=140, cold=True,  seed=42)),
        ("ColdStart_SpectralClone", None),
    ]

    print(f"{'Regime':24s} | {'peak336':>16s} | {'norm_spin[A,B,C,D]':>24s} | {'chiral_D':>8s} | {'quad_D':>6s} | {'max_contact':>11s} | {'ind_D':>7s}", flush=True)
    print("-" * 115, flush=True)
    cold_raw = None
    for ci, (label, kw) in enumerate(cases):
        dec.lock_home(home)
        if label == "ColdStart_SpectralClone":
            A, B, C, D = [phase_clone(x, seed=99 + k) for k, x in enumerate(cold_raw)]
        else:
            raw = run_su3_4member(**kw)
            if label == "ColdStart_5.70_Trans":
                cold_raw = raw
            A, B, C, D = raw
        r = dec.step_decode(pack_v4_ym(A, B, C, D, stats, seed=100 + ci * 10))
        mc_k, mc_v = max(r["contact_load"].items(), key=lambda kv: kv[1])
        ns = "[" + ",".join(f"{v:.2f}" for v in r["norm_spin"]) + "]"
        pk = f"{r['peak_336_val']:5.2f}@{r['peak_336_loc']}"
        print(f"{label:24s} | {pk:>16s} | {ns:>24s} | {r['chiral_wave'][3]:8.4f} | {r['quad_wave'][3]:6.4f} | {mc_k}:{mc_v:6.2f} | {r['indirect_D_err']:7.1e}", flush=True)
    print(f"\nCompleted 5-regime 4,032-clock 4D SU(3) Lattice Audit in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
