# Release Notes — `yang-mills-lattice-invariants` v0.3.1

## Highlights
1. **Non-Cubic $(N_t, N_x, N_y, N_z)$ Lattice Generalization (Bug Fix):**
   - Generalized `build_sparse_4d_sun_laplacian`, `build_sparse_4d_adjoint_su3_laplacian`, `build_sparse_4d_adjoint_su2_laplacian`, `su2_4d_metropolis_sweep`, `lam0_fund_z3_warm_multipass`, and `lam0_fund_z2_zero_gf` from cubic $L^4$ to arbitrary asymmetric 4D lattices.
2. **Finite-Temperature 4D-vs-3D Casimir Deconfinement Split (`--finite-t-casimir`, `spatial_slice_r_cas`, Eq. 118):**
   - Adds $\Delta R_{\text{Cas}}^{(T)} = R_{\text{Cas}}^{(4\text{D})}(N_t \times N_s^3) - R_{\text{Cas}}^{(\text{spatial})}(N_s^3)$ to probe electric deconfinement alongside persistent spatial magnetic confinement with zero gauge fixing.
   - Verified against a cubic $6^4$ ($T = 0$) null control: cubic $6^4$ stays flat (`+0.0124` at $\beta = 5.40$ vs `+0.0101` at $\beta = 6.10$), while finite-$T$ $4 \times 6^3$ widens 3–5× across $\beta_c \approx 5.69$ (`+0.0120` $\to$ `+0.0609`) in lockstep with the Polyakov loop jump.
