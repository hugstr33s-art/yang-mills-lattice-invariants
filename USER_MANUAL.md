# Yang-Mills Lattice Invariants — Complete User's Manual (v0.4.1)

**Authors:** Christopher Daniel Kelley & Soren  
**Repository:** `https://github.com/hugstr33s-art/yang-mills-lattice-invariants`  
**Zenodo DOI:** `10.5281/zenodo.25108949`  
**Dependencies:** Python 3.9+, `numpy`, `scipy` (100% CPU-only)

---

# Part I — Human User's Manual

## 1. Quick Start & Verification
```bash
git clone https://github.com/hugstr33s-art/yang-mills-lattice-invariants.git
cd yang-mills-lattice-invariants
pip install -r requirements.txt

# Run the standalone 3D/4D SU(2) & SU(3) lattice suite
python3 yang_mills_lattice_suite.py
```

## 2. Core Components & Capabilities
- **`yang_mills_lattice_suite.py`:** Standalone CPU-only lattice gauge theory engine supporting:
  - 3D & 4D $SU(2)$ and $SU(3)$ Cabibbo-Marinari heatbath (`sun_4d_cabibbo_marinari_sweep`) + microcanonical overrelaxation (`su3_4d_overrelaxation_sweep`, `compound_sweep_4d_su3`).
  - Wilson loops (with multi-hit variance reduction), $Z_3$ Polyakov loops, improved 4D topological charge (`topo_charge_4d_improved`), covariant Laplacian, and staggered Dirac spectra.
- **`audits/operator_senses_v5.py`:** 22 pure-math operator senses including `B_Z3^(12)` (`+11.2σ`), heat-kernel `+12.4σ`, `24×` Complex Mobility Angle hysteresis at $\beta_c = 5.70$, and Sense `#21` adaptive Lie-algebra SVD automatically discovering the exact `d = (8, 8)` Gell-Mann generators of $\mathfrak{su}(3)$ at `S3 = 1.0000`.
- **`audits/watchmaker_v606_mc_thermalization_audit.py`:** Zero-parameter **Monte Carlo Thermalization & Detailed-Balance Auditor** powered by **Watchmaker v6.0.6** (`watchmaker-time-irreversibility`).

## 3. Blind Monte Carlo Thermalization & Detailed-Balance Auditing (with Watchmaker v6.0.6)
In true thermalized equilibrium, a Markov chain obeying detailed balance is strictly **time-reversible**. Near the deconfinement transition ($\beta_c = 5.70$), critical slowing down makes fixed `n_therm` guesses unreliable. Clone `watchmaker-time-irreversibility` alongside this repo and run:
```bash
PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v606_mc_thermalization_audit.py
```
**How to read the output:**
- **`EQUILIBRIUM / TIME-REVERSIBLE` (`GHOST` / `d < 1.5`):** Your chain has reached detailed-balance equilibrium.
- **`SLIP` coin face firing (e.g., `SLIP|G29_SpatialDispArrow d = +2.40` at $\beta_c = 5.70$):** Even when `LOCK` and `ORG` look equilibrated, `SLIP` (the other side of the coin) detects residual critical-slowing-down drift—increase `n_therm` until `SLIP` goes quiet!

---

# Part II — AI & Autonomous Agent Manual

## 4. Programmatic Contract (`yang_mills_lattice_suite.py`)
- **4D $SU(3)$ Gauge Field Shape:** `U` has shape `(L, L, L, L, 4, 3, 3)`, `dtype=np.complex128`.
  - Cold start: identity `3x3` matrices everywhere. Hot start: `ym.haar_random_sun((L, L, L, L, 4), 3, rng)`.
- **`ym.compound_sweep_4d_su3(U, beta, rng, n_or=3)`:** Mutates `U` in place with 1 Cabibbo-Marinari heatbath sweep + `n_or` overrelaxation sweeps.
- **`ym.mean_plaquette_4d_sun(U, Nc=3) -> float`:** Returns normalized average plaquette $\frac{1}{N_c}\mathrm{Re}\,\mathrm{Tr}\,U_{\mu\nu}$.

## 5. Hard Guardrails for AI Agents
1. **Never assume `n_therm = 50` is sufficient near $\beta_c = 5.70$:** Always verify thermalization empirically with Watchmaker v6.0.6 (`watchmaker_v60_core_audit` + `scan_event_horizon`) on multi-observable chains `(plaq, Re P_t, Im P_t, |P_s|)`.
2. **Treat `SLIP`-face signals as physical early warnings, not noise:** At critical points, `SLIP` detects residual non-thermalization before bulk `LOCK` or `ORG` gears respond.
3. **Preserve $\mathcal{T}$-Even Pre-Processing:** Never pass `np.diff` or causal running averages of Monte Carlo observables into Watchmaker; pass raw sweep-by-sweep observables `(n_meas, 4)`.

---

## Watchmaker v9.0 ("God's Clock Edition") Second-Look Audit

Run the upgraded v9.0 second-look 4D `SU(3)` MC thermalization and phase audit (8 Faces + 11 Pure-Math Pillars + Face 8 Algebraic Reference Manifold):

```bash
PYTHONPATH=/path/to/watchmaker-time-irreversibility python3 audits/watchmaker_v90_mc_second_look_audit.py
```

**Verified Second-Look Findings (`L=4`, 6 seeds):**
- **Detailed Balance Verified Across All 8 Faces & 11 Pillars:** Equilibrated chains at `beta = 5.40`, `5.70`, and `6.00` all remain strictly `EQUILIBRIUM / TIME-REVERSIBLE` (`F7_Lyap ≈ 0`, `P9_Bisp ≈ 0`, `TL = +0.000` at `5.40` and `5.70`).
- **Cold-Start Thermalization (`beta = 5.70`):** Early sweeps (`0..120`) exhibit strong critical reddening (`Chrp11 = -0.3319`, `TL = +0.0380`), relaxing to `Chrp11 = -0.0503` by sweeps `200..320` (`G27D_NonAbelianHolonomy` Horizon `Z = 4.18`).
- **Zero-Parameter Critical Slowing Down (`Confined 5.40 -> Critical 5.70`):** Face 6 Breathing Thermometer peaks dead-center at the critical deconfinement transition (`Brth = 1.74`, `geo = 102.9°`, Compass: `SLOWING_DOWN/DILATED | ENERGY_CONTAGION_FLIPPED`) vs. `Brth = 1.62` at `6.00`.

---

## Watchmaker v9.2 (Pillar 12 `SpNR12`) Second-Look Audit

```bash
PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v92_mc_second_look_audit.py
```

- **Verified Live (`L=4`, 6 seeds):** `Equil Critical_5.70` holds `P12_SpNR = +0.000`, `TL = +0.000` (`EQUILIBRIUM / TIME-REVERSIBLE`); `Equil Deconfined_6.00` holds `P12_SpNR = -0.013`. Face 8 distances confirm critical peaking (`Confined -> Critical 5.70`: `geo = 102.9°`, `Brth = 1.74` vs. `Deconfined 6.00`: `geo = 93.7°`, `Brth = 1.62`).
