# Release Notes — `yang-mills-lattice-invariants` v0.3.0

## Highlights
1. **Zero-Gauge-Fixing 4D Casimir Spectral Ratio $R_{\text{Cas}}$ (Module 7, `--casimir-4d`, Eqs. 110 & 113):**
   - Introduces the exact $SU(N) \times \mathbb{Z}_N$-invariant confinement diagnostic
     $R_{\text{Cas}} = \frac{C_2(\text{fund})}{C_2(\text{adj})}\frac{\lambda_0(-\Delta_{\text{adj}})}{\lambda_0^{\mathbb{Z}_N}(-\Delta_{\text{fund}})}$
     requiring **zero** Landau gauge fixing (`|R_Cas(U) - R_Cas(g U g^+ z_3)| ~ 10^-13`), paired with the dual plaquette-excess observable $\Delta_P = \lambda_0^{\mathbb{Z}_N} - 8(1 - P^{1/4})$.
   - Verified across $4^4 \to 6^4 \to 8^4$ 4D $\mathrm{SU}(3)$ (at $\beta = 5.7$, $R_{\text{Cas}} = 0.7176 \pm 0.0024$, $+117\sigma$ from $1$) and **4D $\mathrm{SU}(2)$ universality** ($C_2(\text{adj})/C_2(\text{fund}) = 8/3$: $R_{\text{Cas}} = 0.5462 \to 0.6675$ from $\beta = 2.0 \to 5.0$).
2. **Polyakov-Phase Warm-Start + Multi-Pass $\mathbb{Z}_3^4$ Coordinate Descent (`lam0_fund_z3_warm_multipass`, Eq. 116):**
   - Cures the greedy single-pass local-minimum trap on multi-axis center twists, matching the exhaustive all-81 $\mathbb{Z}_3^4$ global minimum to `1.8e-15 – 5.7e-14` in ~17 sparse eigensolves.
3. **Brown–Woch 4D $\mathrm{SU}(3)$ Microcanonical Over-Relaxation (`su3_4d_overrelaxation_sweep`):**
   - Eliminates hot-vs-cold hysteresis near the $\beta = 5.7\text{--}6.0$ crossover via compound 1-HB + 3-OR sweeps.
4. **Zero-Hand-Picked Blind 4D $\mathrm{SU}(3)$ Audit (`--blind-audit`):**
   - Samples 6 random couplings $\beta \in [5.2, 11.0]$ with random hot/cold starts and random injected $\mathbb{Z}_3^4$ twists on $6^4$ $\mathrm{SU}(3)$, confirming clean phase separation and zero hysteresis with a single fixed observable pair.
5. **Backward Compatibility:** All 6 `v0.2.0` modules (`--vortex-ablation`, `--large-nc`, `--z3-polyakov`, `--dyson-triad`, `--chiral-dirac`, `--topology-4d`) are preserved intact.
