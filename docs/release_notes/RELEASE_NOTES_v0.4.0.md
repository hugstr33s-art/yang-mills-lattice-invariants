# Release Notes — `v0.4.0` (Passes 91–100 Reproducibility & Unified Operator Senses)

- Added `audits/` directory containing portable, zero-HPC reproduction scripts for Passes 91–100 plus the calibrated `operator_senses_v1.py` module.
- Added Pass 99–100 findings to `README.md`: Cauchy–Riemann $\Delta\Phi = \Phi - 45^\circ$ calibration, Class II-A ($SU(3)$) vs. Class II-B (Nishimori Spin Glass) split, and the 18-state cross-domain Effective Sensory Dimension ($3.04 / 7$).
- Verified all scripts compile cleanly with zero hardcoded paths on pure `numpy>=1.24, scipy>=1.10`.
