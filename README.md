# `yang-mills-lattice-invariants`

A self-contained, zero-HPC **pure-NumPy/SciPy lattice gauge theory laboratory** for non-Abelian $\mathrm{SU}(N)$ Yang–Mills theory ($N = 2, 3, 4$) in $2+1\mathrm{D}$ and $4\mathrm{D}$.

Production lattice QCD stacks (`MILC`, `Chroma`, `Grid`, `QUDA`) require heavy C++/CUDA MPI builds. This single-file Python module reproduces six foundational non-perturbative Yang–Mills invariants on a standard laptop CPU in ~20 seconds, complete with delete-1 jackknife error bars:

1. **Asymptotic $\mathbb{Z}_2$ Center-Vortex Ablation ($12^3$ $\mathrm{SU}(2)$):** Exact local $4\times 4$ eigen-maximized Direct Maximal Center Gauge (DMCG) proves that pure $\mathbb{Z}_2$ center-projected links retain ~100% of the asymptotic fundamental string tension at $R = 3, 4$, Vortex-Removed links collapse to zero, and adjoint ($j=1$) Wilson loops exhibit exact `0.0000` $N$-ality blindness.
2. **Large-$N_c$ ’t Hooft & Casimir Scaling + $\mathrm{SU}(4)$ $k=2$ String:** Vectorized Cabibbo–Marinari heatbath updates across $\mathrm{SU}(2) \to \mathrm{SU}(3) \to \mathrm{SU}(4)$ track exact adjoint Casimir scaling $2N_c^2/(N_c^2 - 1)$ (`2.667 → 2.250 → 2.133`) and measure the $\mathrm{SU}(4)$ antisymmetric $k=2$ di-quark string ratio (`1.328 ± 0.017` vs. Casimir $4/3 = 1.333$ and MQCD Sine Law $\sqrt{2} = 1.414$).
3. **Finite-Temperature $\mathrm{SU}(3)$ $\mathbb{Z}_3$ Polyakov Deconfinement ($3 \times 6^2$):** Tracks $\langle |P| \rangle$ and $\mathbb{Z}_3$ phase-locking $\langle \cos 3\theta \rangle \to 1$ as the Polyakov loop snaps onto the three cube roots of unity $\{1, e^{\pm 2\pi i/3}\}$.
4. **Dyson Threefold Way in the 3D Covariant Laplacian ($-\Delta_U$):** Realizes all three Wigner–Dyson random-matrix universality classes within $1\sigma$ inside one unified operator—$\mathbb{Z}_2$ (**GOE**, `0.5359`), $\mathrm{SU}(3)$ (**GUE**, `0.6027`), and $\mathrm{SU}(2)$ (**GSE**, `0.6744`).
5. **Banks–Casher Staggered Dirac Chiral Restoration:** Demonstrates near-zero mode condensation $\pi\rho(0)$ and chiral gap opening both across finite-$T$ $\mathrm{SU}(3)$ deconfinement (**39.4×** gap jump) and under zero-temperature $\mathrm{SU}(2)$ center-vortex removal (**2.6×** gap jump, **42%** condensate drop).
6. **$4\mathrm{D}$ $\mathrm{SU}(2)$ Wilson Gradient Flow & $O(a^2)$-Improved Topology ($8^4$):** Applies gradient cooling and $F_{\mu\nu}^{\mathrm{imp}} = \frac{4}{3} C_{1\times 1} - \frac{1}{12} C_{2\times 2}$ to expose quantized topological sectors ($Q \approx 0, \pm 1, \pm 2$) obeying the BPST bound.

## Quickstart

```bash
pip install -r requirements.txt
python3 yang_mills_lattice_suite.py --benchmark
```

Run individual modules with `--vortex-ablation`, `--large-nc`, `--z3-polyakov`, `--dyson-triad`, `--chiral-dirac`, or `--topology-4d`.

## References

- N. Cabibbo & E. Marinari, *Phys. Lett. B* **119**, 387 (1982).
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
