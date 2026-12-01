# Parallel Davidson Eigensolver Final Report Outline

**Project:** Parallel Davidson Eigensolver for Electronic-Structure Calculations  
**Team:** Ruifeng Xu, Nana Debrah Fosu, Weijun Pan, Huaiyu Wang, Md Azmal Bin Adil  
**Course:** ECE 759, Fall 2026  
**Companion:** [10-minute presentation outline](final-presentation-outline.md)

Develop this outline into approximately **7–9 pages of main text**, plus references and a reproducibility appendix. This is a suggested allocation, not a course requirement. Bracketed entries identify text, tables, and graphs to fill in. The report should connect numerical correctness, CPU scaling, GPU overhead, and matrix shape to the performance observed in this project.

| Section | Suggested pages |
| --- | ---: |
| Abstract | 0.25 |
| Introduction and project scope | 0.75 |
| Algorithm and numerical safeguards | 1.00 |
| Implementation | 1.25 |
| Experimental methodology | 1.00 |
| Results and analysis | 2.50 |
| Limitations and future work | 0.75 |
| Conclusions | 0.50 |
| **Main text total** | **8.00** |

## Abstract

Write 150–200 words covering the problem, implemented methods, principal measurements, and conclusion.

- Problem: compute a few lowest eigenpairs of dense real symmetric matrices, motivated by electronic-structure calculations.
- Methods: C++ serial Davidson, OpenMP matrix-vector parallelism, CUDA offloading, and comparison with PySCF and SLEPc.
- Main CPU result: approximately 7.73× OpenMP speedup at eight physical cores for `n=4096`, relative to OpenMP-1.
- Main GPU result: a 76.5× matrix-vector speedup becomes a 2.48× complete-solve speedup at `n=2048`, relative to the serial implementation on the GPU benchmark machine.
- Conclusion: memory layout, matrix shape, synchronization, and data movement determine useful acceleration; controlled thread placement makes comparisons interpretable.

**Ready-to-use sentence:** “The experiments show that accelerating the dominant kernel can expose new overheads, making complete-solve timing essential when evaluating parallel eigensolvers.”

## 1 Introduction and project scope

### 1.1 Scientific motivation and objective

- Explain why occupied electronic states motivate computing only a few low eigenpairs rather than a complete spectrum.
- State the mathematical task: `A X = X Λ`, with real symmetric `A`, `XᵀX ≈ I`, and `k ≪ n`.
- Define success as convergence, independently verified residuals and orthogonality, and measured performance across sizes and execution configurations.
- Introduce the research question: which parallelization strategy improves complete-solve time, and what limits further scaling?

### 1.2 Delivered scope versus the proposal

**[Table 1 — Proposal commitments and final status]**

| Proposal item | Material to discuss |
| --- | --- |
| Serial and OpenMP Davidson | Implemented and evaluated for the lowest eigenpairs |
| Additional parallel implementation | CUDA implemented on the GPU branches |
| Accuracy and reproducible benchmarks | NumPy references; residual/orthogonality checks; audited Euler CPU experiments |
| Optimized-library comparison | PySCF/OpenBLAS and external SLEPc GD; separate GEMM/OpenBLAS study |
| Memory layout and data movement | Row-major matrices, contiguous GPU basis vectors, packed GEMM panels, and device residency; connect these choices to locality and transfer costs |
| Complex Hermitian support | Complex matrix storage/multiplication exists; evaluated Davidson solver is real symmetric |
| Optional Li/Be SCF demonstration | Structure/settings scaffolding exists; a complete SCF demonstration remains future work |

Clarify that SLEPc's MPI execution is an external comparison, not a custom MPI Davidson implementation. Source: `docs/proposal.docx`, branch implementations, and [Euler report][euler-report].

## 2 Algorithm and numerical safeguards

### 2.1 Validated Davidson iteration

Present concise pseudocode or numbered equations:

1. Initialize guesses from unit vectors at the smallest diagonal entries; orthonormalize them.
2. Cache `AV` for accepted basis vectors.
3. Form `H = VᵀAV` and diagonalize the small projected matrix with Jacobi rotations.
4. Select the `k` lowest Ritz pairs; form `X = VY` and `R = (AV)Y − XΛ`.
5. Stop when every residual norm is below tolerance; otherwise precondition, orthogonalize, and append independent corrections.

**[Figure 1 — Davidson iteration diagram]** Show cached `V/AV`, projection, small eigensolve, residual test, and expansion. Label the CPU/GPU boundary used by CUDA. Source: `master:davidson.cpp` and `cuda-backend:davidson.cu`.

### 2.2 Stability and cost

- Explain two-pass orthogonalization and the relative dependent-vector threshold `1e-8`.
- Describe the CPU sign-preserving denominator clamp `1e-8` and raw-residual fallback.
- Note the GPU's different `1e-12` preconditioner safeguard; avoid describing all backend algorithms as numerically identical.
- Discuss `O(n²)` dense matrix storage and matrix-vector work, growing projection/orthogonalization work, and the validated solver's absence of restart.
- Define the three validation quantities: maximum eigenvalue error, maximum `‖Ax−λx‖₂`, and `‖XᵀX−I‖F`.

## 3 Implementation

### 3.1 Serial and OpenMP

- Describe row-major `A`, contiguous reads within each matrix row, cached matrix-vector products, and per-kernel timing.
- Explain static OpenMP scheduling over matrix rows. Each row retains serial summation order; other solver stages remain serial.
- Discuss the baseline's repeated out-of-line `Matrix::cols()` call as a known optimization limitation when interpreting speedups against serial.

### 3.2 CUDA

- Describe device-resident `A`, `V`, and `AV` across iterations; shared-memory tiled products for newly added basis columns; projection/reduction kernels; and fused residual/preconditioner work.
- Explain row-major `A` and column-major `V/AV`: each basis vector occupies contiguous device memory for coalesced vector accesses.
- Identify the host Jacobi solve and small projected-matrix/eigenvector transfers.
- Explain that device allocations, matrix preparation, and initial transfer occur inside each timed solver call; residency is across iterations within that call.
- Describe the original two-pass sequential Gram–Schmidt dot/update implementation and its frequent host synchronizations.
- Explain the `optimize-gpu-orthog` change: batched coefficients and fused updates implement two-pass classical Gram–Schmidt. **[Fill: correctness and before/after timing for this revision.]** Existing CUDA results describe the earlier backend.

### 3.3 Matrix multiplication and experimental extensions

- Describe the separate blocked SIMD/OpenMP GEMM study: packed matrix panels feed register tiles, improve cache reuse, and require extra copying. Include edge handling and the OpenBLAS comparison.
- Identify master's AVX-512 16×8 packed kernel and templated matrix class as a separate implementation path.
- Explain that `davidson_new.cpp` experiments with restarting, block products, and cached `AV`, but targets the **largest signed eigenvalues** and returns a convergence boolean. It is outside the validated lowest-eigenpair benchmark.
- State the integration boundary: square-GEMM results do not measure a Davidson acceleration; the validated `davidson.cpp` does not invoke that GEMM path.

### 3.4 Memory layout and locality

Connect these implementation choices to the proposal's study of memory layout and data movement. **[Figure 1b — Storage and access diagram]** Sketch row-major `A`, contiguous column-major GPU basis vectors, packed GEMM panels, and host/device transfers. Explain locality, reuse, and packing/transfer costs; separate measured timings from layout-based explanations. Sources: `matrix.cpp`, `cuda-backend:davidson.cu`, and the GEMM branch.

## 4 Experimental methodology

### 4.1 Inputs and correctness

- Specify seed 759, diagonal `Aii=i+1`, symmetric off-diagonal entries drawn from `[-1,1)/n`, four requested roots, and residual tolerance `1e-8` for performance experiments.
- Cover the small tridiagonal `n=8,64` checks, dependent-vector tests, independent residual recomputation, and NumPy `eigvalsh` references outside timing.
- Explain identical input/guess bytes and checksums across solvers.

### 4.2 Separate experiment groups

Thread/core/NUMA placement controls where execution and first-touch allocation occur. Record it as an experimental control, separately from the array layouts and access patterns in Section 3.

**[Table 2 — Hardware, software, placement, and timing boundaries]**

| Group | Required setup and timing description |
| --- | --- |
| Euler E6 CPU | EPYC 9254 node; nested 1/2/4/8 physical cores on socket 0; pinned first-touch; GCC 14.3.1; two sweeps over `n=64–4096` |
| CUDA snapshot | RTX 4000 Ada, 20 GB; 24-core host under WSL2; CUDA 13.3/GCC 13.3; `n=512–2048`; host model not recorded in README |
| Euler GEMM | Separate 24-core placement across sockets; square and thin products; OpenMP OpenBLAS comparison |

For E6, report one warm-up and at least five measured calls **and** one accumulated timed second, capped at 200 calls. Seventy-five configurations reached the cap before one second. Preserve both sweep medians; they are neither pooled samples nor confidence intervals. The CUDA snapshot uses one warm-up plus five timed solves.

Define `S(p)=T(1)/T(p)` and `E(p)=S(p)/p`; use **OpenMP-1** for OpenMP scaling. SLEPc times include setup plus solve and use maximum rank elapsed time. Explain differences in restart, preconditioning, stopping rules, and iteration counts across library solvers. Do not pool different machines or experiment groups into one speedup chart.

## 5 Results and analysis

### 5.1 Numerical correctness

**[Table 3 — Validation by experiment and backend]** Include convergence, eigenvalue error, residual, orthogonality, iteration count, and final subspace size where available.

- E6: all 182 configurations passed, covering 22,569 measured solves. Worst recorded errors: eigenvalue `8.9484e-13`, residual `9.6107e-9`, orthogonality `5.9767e-15`.
- CUDA README snapshot: all benchmark solves converged; maximum residual `8.31e-9`, eigenvalue error `3.05e-13`, orthogonality `4.96e-15`.
- Keep these summaries tied to their respective runs. Sources: [E6 report][euler-report], `baselines-euler:docs/baselines/details.md`, and [CUDA README][cuda-readme].

### 5.2 CPU scaling and external solver comparison

**[Figure 2 — E6 strong scaling]** Plot 1/2/4/8 cores against speedup, with an ideal line and both sweeps distinguished. **[Figure 3 — E6 solve time versus matrix size]** Plot OpenMP, PySCF, and SLEPc at selected resource counts; use a logarithmic time axis if needed. Source: `baselines-euler:results/euler/E6_130120/summary.csv`.

At `n=4096`, report sweep 1 / sweep 2:

- OpenMP-8: **78.574 / 78.404 ms**; speedup **7.736 / 7.731×**; efficiency **96.69 / 96.64%**.
- SLEPc-8: **34.939 / 34.693 ms**, faster in absolute time under these settings.
- Discuss PySCF variability, including `n=2048` PySCF-8 at **98.731 / 14.776 ms**; retain both values.

**Ready-to-use sentence:** “Near-linear OpenMP scaling did not make the custom solver the fastest implementation: SLEPc achieved lower absolute solve times at the largest tested size.”

Use E4 versus E6 only as a secondary placement comparison. Separate shared-node jobs do not isolate a causal NUMA effect; resident-page locality was not measured.

### 5.3 CUDA acceleration and remaining overhead

**[Figure 4 — Complete-solve comparison on the CUDA machine]** At `n=2048`, use serial **97.22 ms**, OpenMP-8 **13.69 ms**, CUDA **39.17 ms**, and PySCF-8 **8.60 ms**.

**[Figure 5 — CUDA profile]** Plot labeled profile categories for `n=512,1024,2048`. Source: [CUDA README][cuda-readme], “Kernel profile breakdown.”

- At `n=2048`, serial/CUDA matrix-vector times are **96.39 / 1.26 ms**, a **76.5×** speedup; whole-solve acceleration is **2.48×**.
- CUDA orthogonalization consumes **11.50 ms**; the reported `other` residual is **25.11 ms**.
- Explain synchronization and per-call setup as plausible overhead sources supported by code. `other` is total median minus kernel medians, not a direct PCIe measurement; component medians need not form one measured execution.
- **[Fill: before/after optimized orthogonalization plot.]** Keep this pending until the optimized branch has separate validated measurements.

### 5.4 GEMM throughput and matrix shape

**[Figure 6 — Square versus thin GEMM]** Separate square throughput from thin `4096×4096` by `4096×c` products; label `c=1,4,16`. Source: [GEMM README][gemm-readme].

- Square `n=2048`, 24 threads: blocked GEMM reaches **1082 GFLOP/s** in the reported run.
- Thin `c=4`, 24 threads: only **21% of OpenBLAS throughput**.
- Discuss packing overhead and limited reuse in thin products. Distinguish the measured shape dependence from hypotheses about its causes.

**Ready-to-use sentence:** “The square-matrix throughput result did not predict performance for the thin products relevant to a few-root eigensolver.”

## 6 Limitations and future work

- Restrict conclusions to dense, strongly diagonally dominant synthetic matrices; test clustered spectra and representative electronic-structure operators next.
- Separate within-solver scaling from comparisons involving different iteration/restart/preconditioner choices. SLEPc vector-equivalent matrix-vector counts remain unverified.
- Discuss shared-node variation, first-touch placement without measured page locality, and the serial baseline's optimization weakness.
- Distinguish the retained raw Euler evidence from CUDA/GEMM README summaries, which lack corresponding raw result artifacts in those branches.
- Prioritize validation of batched GPU orthogonalization, persistent allocations across solves, thin-product optimization, and integration of a lowest-eigenpair restarted solver.
- Keep complex Hermitian Davidson and full SCF integration as future extensions.

## 7 Conclusions

Summarize three findings: OpenMP scales well at larger sizes; GPU kernel acceleration is limited by complete-solve overhead; optimized matrix multiplication must match the application's shapes. Close with the next measurement or integration step, rather than an unmeasured performance promise.

## References and reproducibility appendix

Add verified bibliographic references for Davidson, the orthogonalization methods discussed, PySCF, SLEPc/PETSc, OpenMP, CUDA, and OpenBLAS. Cite their precise versions or papers used in the work.

Record these reviewed branch tips; use separate checkouts when reproducing branch-specific commands:

| Branch | Reviewed commit |
| --- | --- |
| `master` | `4b13c7e02f7a99205f75ff2444c22b5f5df27bb8` |
| `baselines-euler` | `0327c7b2e039adfb1ec14eae639e9526e0e9e98d` |
| `cuda-backend` | `ae7cfd04326ed69ba8abb6574ab66f8650ef9fa4` |
| `gemm-blocked-omp` | `1b885309cc1174fdd4e366b5db7da3d9405825a8` |
| `optimize-gpu-orthog` | `88547c89679e4471badf73b4a586360ae28eb01d` |

- **[Fill reproducibility table:]** branch/revision, exact command, compiler flags, package versions, input checksum, affinity, warm-up/repeats, validation thresholds, and output artifact.
- Copy build/launch commands from each branch's README and retained experiment records. CPU tests use `checks/run_davidson_e2e.py`; solver comparisons use branch-specific benchmark drivers; GEMM uses `bench/run_gemm_bench.py`.
- Retain `baselines-euler:results/euler/E6_130120/summary.csv`, `package.json`, `evidence.zip`, hardware/build records, and `docs/baselines/report-audit.json`; include the corresponding E4 records for placement comparisons.
- Distinguish the **numerical source revision/hash**, **benchmark harness hash**, and **reporting branch tip**. E4/E6 share numerical-source/build identity while their placement harnesses differ; the current branch SHA alone is not the identity of the measured executable.
- Attach figure data and scripts. Preserve sweep identifiers and timing units. Clearly label README-derived values and newly collected optimized-GPU results.

[euler-report]: https://github.com/huaiyuhahaha/759project/blob/0327c7b2e039adfb1ec14eae639e9526e0e9e98d/docs/baselines/report.md
[cuda-readme]: https://github.com/huaiyuhahaha/759project/blob/ae7cfd04326ed69ba8abb6574ab66f8650ef9fa4/README.md
[gemm-readme]: https://github.com/huaiyuhahaha/759project/blob/1b885309cc1174fdd4e366b5db7da3d9405825a8/README.md
