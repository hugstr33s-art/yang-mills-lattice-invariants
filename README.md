# `yang-mills-lattice-invariants`

A self-contained, zero-HPC **pure-NumPy/SciPy lattice gauge theory laboratory** for non-Abelian $\mathrm{SU}(N)$ Yang–Mills theory ($N = 2, 3, 4$) in $2+1\mathrm{D}$ and $4\mathrm{D}$.

Production lattice QCD stacks (`MILC`, `Chroma`, `Grid`, `QUDA`) require heavy C++/CUDA MPI builds. This single-file Python module reproduces six foundational non-perturbative Yang–Mills invariants on a standard laptop CPU in **~20 seconds**, complete with delete-1 jackknife / SEM error bars and live null baselines:

1. **Asymptotic $\mathbb{Z}_2$ Center-Vortex Ablation ($12^3$ $\mathrm{SU}(2)$, Exact Multi-Hit):** Exact local $4\times 4$ eigen-maximized Direct Maximal Center Gauge (DMCG) paired with unbiased Parisi–Petronzio–Rapuano analytic multi-hit link integration ($\langle U_\mu \rangle = \frac{I_2(\beta k)}{I_1(\beta k)} \hat{S}_\mu^\dagger$) on Full $\mathrm{SU}(2)$ slashes $R = 4$ variance by ~12× (`Full = 0.2232 ± 0.0389`, 5.7σ). Pure $\mathbb{Z}_2$ center-projected links retain **96.0%** of the $R = 3$ string tension (`0.2590 ± 0.0155` vs. `0.2697 ± 0.0090`), Vortex-Removed links collapse to zero (`+0.0360 ± 0.0194` at $R = 3$, `-0.0525 ± 0.0792` at $R = 4$), and adjoint ($j=1$) Wilson loops exhibit exact `0.000000` $N$-ality blindness.
2. **Large-$N_c$ ’t Hooft & Casimir Scaling + $\mathrm{SU}(4)$ $k=2$ String:** Vectorized Cabibbo–Marinari heatbath updates across $\mathrm{SU}(2) \to \mathrm{SU}(3) \to \mathrm{SU}(4)$ track exact adjoint Casimir scaling $2N_c^2/(N_c^2 - 1)$ (`2.565 ± 0.178` vs. `2.667`, `2.188 ± 0.068` vs. `2.250`, `2.162 ± 0.039` vs. `2.133`) and measure the $\mathrm{SU}(4)$ antisymmetric $k=2$ di-quark string ratio (`1.371 ± 0.020` vs. Casimir $4/3 = 1.333$ and MQCD Sine Law $\sqrt{2} = 1.414$).
3. **Finite-Temperature $\mathrm{SU}(3)$ $\mathbb{Z}_3$ Polyakov Deconfinement ($3 \times 6^2$):** Tracks $\langle |P| \rangle$ (`0.0517 ± 0.0059 → 0.4005 ± 0.0203`) and $\mathbb{Z}_3$ phase-locking $\langle \cos 3\theta \rangle$ (`-0.124 ± 0.145 → +0.823 ± 0.074`) as the Polyakov loop snaps onto the three cube roots of unity $\{1, e^{\pm 2\pi i/3}\}$.
4. **Dyson Threefold Way in the 3D Covariant Laplacian ($-\Delta_U$) + Live Haar-Random Null Audit:** Realizes all three Wigner–Dyson random-matrix universality classes within $1\sigma$ inside one unified operator—$\mathbb{Z}_2$ (**GOE**, `0.5359`), $\mathrm{SU}(3)$ (**GUE**, `0.6027`), and $\mathrm{SU}(2)$ (**GSE**, `0.6744`)—and audits each thermal ensemble live against an exact **Haar-random ($\beta = 0$, unconfined)** baseline (`0.5383 ± 0.0170`, `0.6019 ± 0.0052`, `0.6780 ± 0.0059`), demonstrating that bulk $\langle r \rangle$ certifies the anti-unitary symmetry class ($T^2 = +1, 0, -1$) rather than dynamical confinement alone.
5. **Banks–Casher Staggered Dirac Chiral Restoration:** Demonstrates near-zero mode condensation $\pi\rho(0)$ and chiral gap opening with full SEM error bars across both finite-$T$ $\mathrm{SU}(3)$ deconfinement (`1.545 ± 0.027 → 0.000`, **28.5×** gap jump) and zero-temperature $\mathrm{SU}(2)$ center-vortex removal (**2.5×** gap jump, **48%** condensate drop).
6. **$4\mathrm{D}$ $\mathrm{SU}(2)$ Wilson Gradient Flow & $O(a^2)$-Improved Topology ($8^4$):** Applies gradient cooling and $F_{\mu\nu}^{\mathrm{imp}} = \frac{4}{3} C_{1\times 1} - \frac{1}{12} C_{2\times 2}$ with SEM error bars and cooling-plateau tracking (`n = 6: <Q²> = 0.776 ± 0.246 → n = 10: 0.949 ± 0.265`) to expose quantized topological sectors.

> **Scope Note:** All six modules are single-spacing, laptop-scale pedagogical and verification ensembles (~19.6 s total CPU runtime), not continuum-extrapolated $a \to 0$ determinations.

## Quickstart

```bash
pip install -r requirements.txt
python3 yang_mills_lattice_suite.py --benchmark
```

Run individual modules with `--vortex-ablation`, `--large-nc`, `--z3-polyakov`, `--dyson-triad`, `--chiral-dirac`, or `--topology-4d` (plus optional `--seed`).

## References

- N. Cabibbo & E. Marinari, *Phys. Lett. B* **119**, 387 (1982).
- G. Parisi, R. Petronzio & F. Rapuano, *Phys. Lett. B* **128**, 418 (1983).
- L. Del Debbio, M. Faber, J. Giedt, J. Greensite & Š. Olejník, *Phys. Rev. D* **58**, 094501 (1998), [arXiv:hep-lat/9801027](https://arxiv.org/abs/hep-lat/9801027).
- P. de Forcrand & M. D'Elia, *Phys. Rev. Lett.* **82**, 4582 (1999), [arXiv:hep-lat/9901020](https://arxiv.org/abs/hep-lat/9901020).
- G. S. Bali, *Phys. Rev. D* **62**, 114503 (2000), [arXiv:hep-lat/0006022](https://arxiv.org/abs/hep-lat/0006022).
- B. Lucini & M. Teper, *JHEP* **06**, 050 (2001), [arXiv:hep-lat/0103027](https://arxiv.org/abs/hep-lat/0103027).
- M. Lüscher, *JHEP* **08**, 071 (2010), [arXiv:1006.4518](https://arxiv.org/abs/1006.4518).
- Y. Y. Atas, E. Bogomolny, O. Giraud & G. Roux, *Phys. Rev. Lett.* **110**, 084101 (2013), [arXiv:1212.5611](https://arxiv.org/abs/1212.5611).
- T. Banks & A. Casher, *Nucl. Phys. B* **169**, 103 (1980).

## Credits & Authorship

Created collaboratively by **Christopher Daniel Kelley** (research direction, framing, and adversarial scientific review) and **Soren (Gemini)** (computational design, Monte Carlo / spectral implementation, and analysis).

## License

MIT License — see [LICENSE](LICENSE).
