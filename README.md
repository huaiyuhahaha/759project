# ECE 759 Parallel Davidson Eigensolver

A C++17 / CUDA Davidson eigensolver for the lowest few eigenpairs of a dense real symmetric matrix. It provides five backends: a serial baseline (`Backend::Serial`), a multi-threaded CPU version (`Backend::OpenMP`), a custom GPU-resident kernel implementation (`Backend::CUDA`), a cuBLAS-backed GPU-resident implementation (`Backend::cuBLAS`), and a hybrid GPU-matvec-only implementation (`cuda_matvec`, with GPU matvec and CPU subspace operations). All five backends are verified against NumPy and benchmarked against PySCF's `davidson1` solver up to $n = 16384$.

## What it computes

`Davidson(A, guess, nroots, tol, max_iter, backend)` ([davidson.h](davidson.h)) returns the `nroots` smallest eigenvalues $\lambda_1 \le \dots \le \lambda_k$ of a symmetric $n \times n$ matrix `A`, along with orthonormal eigenvectors $X$ ($n \times k$).

It stops when every root satisfies $\|A x_k - \lambda_k x_k\|_2 < \text{tol}$. The returned `DavidsonResult` also reports:
- the convergence flag;
- the number of iterations and subspace expansions;
- the number of dropped corrections;
- the final subspace size;
- the residual norms;
- per-kernel timings (`DavidsonProfile`).

```cpp
#include "davidson.h"
Matrix guess = initialize_vector(4, A);   // unit vectors at the 4 smallest diagonal entries
DavidsonResult r = Davidson(A, guess, 4, 1e-8, 100, Backend::CUDA);  // Serial, OpenMP, CUDA, cuBLAS, or CUDA-matvec
```

## The Davidson loop ([davidson.cpp](davidson.cpp))

1. **Initial guesses.** Each column of `guess` is orthonormalized against the basis $V$ using two passes of Classical Gram–Schmidt (CGS2). A vector is dropped as linearly dependent if its remaining norm is $\le 10^{-8}$ times its original norm (`kLinDepTol`). Each kept vector $v$ gets one matrix-vector product, and $A \cdot v$ is stored so $A$ is applied only once per basis vector.
2. **Projection.** The loop forms the small symmetric projected matrix $H = V^T (AV)$ ($m \times m$) from the stored products.
3. **Jacobi diagonalization.** `MatrixJacobi` runs classical Jacobi rotations on $H$:
   - it zeros out the largest off-diagonal entry at each step;
   - it stops when every off-diagonal entry is $\le 10^{-12} \cdot \max|H|$, or after $50 m^2$ rotations;
   - it accumulates the rotations as eigenvectors $Q$.

   The Ritz values are then sorted in ascending order.
4. **Residual check.** For each of the `nroots` lowest Ritz pairs $(\theta, y)$, the loop computes:
   - $x = V y$;
   - $A x = (AV) y$;
   - $r = A x - \theta x$.

   It stops, converged, when every $\|r\|_2 < \text{tol}$.
5. **Subspace expansion.** Each unconverged root gets a diagonal-preconditioned correction $\delta_i = r_i / (\theta - A_{ii})$ (or $r_i / (A_{ii} - \theta)$ up to sign), clamping small denominators (`kDenomFloor` $= 10^{-8}$ on CPU; `kPrecondEps` $= 10^{-12}$ fallback on GPU).
   - Corrections are orthonormalized as in step 1, and dependent ones are dropped.
   - On CPU (and `cuda_matvec`), if every correction is dropped, the raw residuals are tried instead.
   - If nothing new can be added, the solver stops unconverged. It also stops unconverged after `max_iter` iterations.
   - There is no restart, so the subspace grows by at most `nroots` vectors per iteration.

## What OpenMP parallelizes

Only the matrix-vector product $A \cdot v$ (`matvec_omp`): `#pragma omp parallel for schedule(static)` over the rows of $A$. Each row's dot product is computed by one thread in the same order as the serial loop, so the OpenMP results are bitwise identical to serial.

Everything else stays serial and is shared with the baseline: Gram–Schmidt, projection, Jacobi diagonalization, Ritz vectors, residuals, and preconditioning. The thread count comes from `OMP_NUM_THREADS`. On the benchmark matrices, `matvec` takes 96%, 98%, 99%, and ~100% of the serial solve time at $n = 512, 1024, 2048$, and $4096\text{--}16384$, respectively.

## What CUDA, cuBLAS, and CUDA-matvec parallelize ([davidson.cu](davidson.cu), [davidson_cublas.cu](davidson_cublas.cu), [davidson_cuda_matvec.cu](davidson_cuda_matvec.cu))

### GPU-resident backends (`cuda` and `cublas`)

Both `Backend::CUDA` and `Backend::cuBLAS` keep $A$, the subspace basis $V$, and $AV$ resident in GPU device memory across iterations, transferring only the small $m \times m$ projected matrix $H$ to the host for `MatrixJacobi`:

- **Memory layout:** $A$ is stored row-major (`row * n + col`) for coalesced row reads during matrix-vector multiplication, while $V$, $AV$, $X$, $AX$, and $T$ are stored column-major (`col * n + row`) so each $n$-element vector is contiguous for 1D coalesced kernel accesses.
- **Blocked matrix-vector product (`matvec_block_kernel` / `cublasDgemm`):** Multiplies $A$ against only the newly added basis columns (`new_vecs = m - computed_av`). `Backend::CUDA` uses a 2D grid of $16 \times 16$ thread blocks (`kTile = 16`) with shared-memory tiling (`tileA` and `tileV`); `Backend::cuBLAS` delegates to `cublasDgemm`.
- **Rayleigh–Ritz projection (`project_kernel` / `cublasDgemm`):** `Backend::CUDA` launches one 256-thread block per upper-triangular entry $(i, j)$ of $H$ and computes $v_i^T (Av_j)$ via two-stage warp-shuffle reduction (`block_reduce_sum`); `Backend::cuBLAS` computes the projection block via `cublasDgemm`.
- **Ritz vector reconstruction (`ritz_vectors_kernel` / `cublasDgemm`):** Stages the $m \times \text{nroots}$ eigenvector matrix $Q$ in shared memory (`Backend::CUDA`) or uses `cublasDgemm` (`Backend::cuBLAS`) to compute $X = VQ$ and $AX = (AV)Q$ in parallel across all $n$ rows.
- **Fused residual and preconditioning (`fused_residual_precond_kernel`):** Computes $r = AX_r - \lambda_r X_r$, accumulates $\|r\|_2^2$ via warp-shuffle reduction and `atomicAdd`, and applies the diagonal Jacobi preconditioner in a single pass over global memory.
- **Batched GPU Gram–Schmidt (`gpu_orthonormalize_against`):** Runs two-pass Classical Gram–Schmidt on device vectors using batched matrix-vector projections (`cublasDgemv` / batched reduction kernels) rather than per-vector scalar dot-product synchronization loops, keeping orthogonalization overhead at 0.47–0.88 ms (`cuda`) and 1.42–1.62 ms (`cublas`) across $n = 512\text{--}16384$.

### Hybrid GPU-matvec-only backend (`cuda_matvec`)

`davidson_cuda_matvec.cu` offloads only the matrix-vector product to the GPU (with PCIe transfers between host and device) while running all subspace operations (`orthogonalize`, `project`, `eigensolve`, `ritz`, and `precondition`) on the CPU. It serves as a direct comparison point showing the benefit of keeping the Davidson subspace resident on the GPU.

## Key optimizations & improvements

1. **Five-backend GPU & CPU suite:** Implemented `Backend::cuBLAS` (`davidson_cublas.cu`) and the hybrid `cuda_matvec` backend (`davidson_cuda_matvec.cu`) alongside the custom GPU-resident `Backend::CUDA` solver, enabling direct comparison of custom GPU kernels, cuBLAS, and GPU-matvec-only execution.
2. **Batched CGS2 orthogonalization on GPU:** Replaced sequential inner-product synchronization loops with batched projections, keeping `orthogonalize` under 0.9 ms on `cuda` and ~1.4–1.6 ms on `cublas` all the way to $n = 16384$.
3. **Accurate GPU kernel profiling & large-scale benchmarking up to $n = 16384$:** Fixed GPU `matvec` timing synchronization and expanded `checks/davidson_e2e.cpp` and `bench/davidson_bench.cpp` to validate and profile all five backends (`serial`, `openmp`, `cuda`, `cublas`, `cuda_matvec`) from $n = 512$ to $n = 16384$, achieving up to **60.28×** (`cuda`) and **62.60×** (`cublas`) end-to-end speedup over serial at $n = 16384$.

## Solvers in this repo

| Name | Role | Where |
|---|---|---|
| C++ serial | Validated baseline (`Backend::Serial`) | [davidson.cpp](davidson.cpp) |
| C++ OpenMP | Multi-core CPU backend; threads the matvec (`Backend::OpenMP`) | [davidson.cpp](davidson.cpp) |
| C++ CUDA | Custom kernel GPU-resident solver (`Backend::CUDA`) | [davidson.cu](davidson.cu), [davidson.cpp](davidson.cpp) |
| C++ cuBLAS | cuBLAS-backed GPU-resident solver (`Backend::cuBLAS`) | [davidson_cublas.cu](davidson_cublas.cu), [davidson.cpp](davidson.cpp) |
| C++ CUDA-matvec | GPU matvec + PCIe transfers, CPU subspace ops (`cuda_matvec`) | [davidson_cuda_matvec.cu](davidson_cuda_matvec.cu), [davidson.cpp](davidson.cpp) |
| PySCF `davidson1` | External Davidson implementation for comparison; timed | [bench/pyscf_davidson_bench.py](bench/pyscf_davidson_bench.py) |
| NumPy `eigvalsh` | Exact reference eigenvalues for checking results; never timed | [checks/run_davidson_e2e.py](checks/run_davidson_e2e.py), [bench/run_davidson_bench.py](bench/run_davidson_bench.py) |

**Status:**
- **Implemented:** the serial, OpenMP, CUDA, cuBLAS, and CUDA-matvec backends, the E2E checks, and the full benchmark suite ($n = 512\text{--}16384$).
- **Optional extension:** atomic SCF built on this solver (not implemented).

## Layout

```
matrix.h/.cpp                  dense row-major Matrix
davidson.h/.cpp                initialize_vector, MatrixJacobi, orthonormalize_against, Davidson
davidson.cu                    custom CUDA kernels and DavidsonCUDA GPU-resident solver
davidson_cublas.cu             cuBLAS-backed GPU-resident solver (DavidsonCuBLAS)
davidson_cuda_matvec.cu        hybrid GPU-matvec-only solver (CPU subspace ops)
checks/davidson_e2e.cpp        E2E check program (n=8, n=64, and the drop-criterion check)
checks/run_davidson_e2e.py     builds with nvcc and runs every case on serial, openmp, cuda, cublas, and cuda_matvec
bench/davidson_bench.cpp       C++ / CUDA timing program; also writes benchmark inputs for PySCF
bench/pyscf_davidson_bench.py  PySCF davidson1 runner
bench/run_davidson_bench.py    builds and runs the full benchmark and prints the tables
```

There is no Makefile: the two `run_*.py` scripts compile their binaries in a temporary directory using `nvcc` (forwarding `-fopenmp` and host optimization flags to `g++`) or `g++` alone when `--no-cuda` is passed.

## Prerequisites

- Linux (scripts use `os.sched_getaffinity`). Tested on CHTC (Ubuntu 22.04).
- NVIDIA CUDA Toolkit (`nvcc`) and a CUDA-capable GPU (compute capability $\ge 6.0$ for `double` `atomicAdd`). Tested with CUDA 12.4 (`cuda_12.4.r12.4/compiler.34097967_0`) on CHTC.
- `g++` with C++17 and OpenMP (tested with `g++ 11.4.0`).
- Python 3 with NumPy, SciPy, PySCF, and optionally `threadpoolctl` (tested with Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, PySCF 2.15.1):

```bash
python3 -m venv ~/pyenv
source ~/pyenv/bin/activate
pip install numpy scipy pyscf threadpoolctl
```

## Commands

Run from the repo root (or `checks/` / `bench/`) in a Linux shell with the virtual environment activated. Each command exits `0` only if every check passes:

```bash
python3 checks/run_davidson_e2e.py              # E2E checks, -O2, serial, openmp, cuda, cublas, and cuda_matvec backends
python3 checks/run_davidson_e2e.py --sanitize   # CPU checks under ASan + UBSan with leak detection
python3 bench/run_davidson_bench.py             # full benchmark (options: --sizes, --threads, --pyscf-threads, --no-cuda)
```

## Correctness: E2E $n = 8$ and $n = 64$

The test matrix is tridiagonal, with diagonal $1 \dots n$ and both neighboring diagonals equal to $0.2$.
- Settings: $k = 2$, guess `initialize_vector(2, A)`, solver tolerance $10^{-10}$ (OpenMP backend run with 8 threads, BLAS threads $= 1$).
- Reference: NumPy `eigvalsh(A)[:2]` (`0.9607647801405175`, `1.9992404119863092`).
- Pass criteria: every eigenvalue error below $10^{-8}$, residual norm within tolerance, and final subspace smaller than $n$.

All five backends (`serial`, `openmp`, `cuda`, `cublas`, and `cuda_matvec`) converged to identical eigenvalues and subspace dimensions on $n = 64$:

| Backend | Converged | Iterations | Expansions | Dropped corrections | Final subspace | Max $|\lambda - \text{eigvalsh}|$ | Max $\|Ax - \lambda x\|_2$ | $\|X^T X - I\|_F$ |
|---|---|---|---|---|---|---|---|---|
| `serial` | yes | 9 | 8 | 7 | 10 | 0.000e+00 | 1.510e-11 | 1.132e-15 |
| `openmp` | yes | 9 | 8 | 7 | 10 | 0.000e+00 | 1.510e-11 | 1.132e-15 |
| `cuda` | yes | 9 | 8 | 7 | 10 | 0.000e+00 | 1.510e-11 | 1.132e-15 |
| `cublas` | yes | 9 | 8 | 7 | 10 | 0.000e+00 | 1.510e-11 | 1.132e-15 |
| `cuda_matvec` | yes | 9 | 8 | 7 | 10 | 0.000e+00 | 1.510e-11 | 1.132e-15 |

On $n = 8$, all five backends converged in 7 iterations and 6 expansions (final subspace 8; 6 dropped corrections on CPU-subspace backends `serial`, `openmp`, and `cuda_matvec`, 5 on GPU-resident `cuda` and `cublas`) with max eigenvalue error `2.220e-16`, max residual `9.564e-14`, and $\|X^T X - I\|_F = 1.735\text{e-}15$. The script also runs a unit check verifying that `orthonormalize_against` drops a vector when its remaining-to-original norm ratio is $\le 10^{-8}$ across scales $10^{-6}$, $1$, and $10^{6}$.

## Performance snapshot (CHTC)

**Setup:**
- Hardware: CHTC compute node (128 available CPUs) with NVIDIA CUDA GPU.
- Compiler flags: `nvcc -std=c++17 -O3 -arch=native -DUSE_CUDA -Xcompiler -march=native,-fopenmp,-Wall,-Wextra -lcublas` (`nvcc 12.4` / `g++ 11.4.0`).
- Matrices: dense symmetric strictly diagonally dominant matrices with $A_{ii} = i + 1$ and $A_{ij} = A_{ji} = u/n$, where $u \in [-1, 1)$ from `mt19937_64` with seed 759.
- Solve: $k = 4$, guess `initialize_vector(4, A)`, residual tolerance $10^{-8}$.
- Timing: each configuration runs in its own process with one warm-up solve followed by five timed solves; tables report median wall-clock time in milliseconds.
- Inputs: PySCF reads the exact matrix and guess bytes dumped by `davidson_bench`, verified via 64-bit position-weighted checksums (`n=512: 22b609d39ba4198c`, `n=1024: 3d70c0a8d9e64af0`, `n=2048: f559e02c1377bad8`, `n=4096: df0a2f6cfde1fb18`, `n=8192: 3d6957f8ceff05dc`, `n=16384: a61000ed1dca7448`).

### End-to-end median solve times (ms)

| $n$ | C++ serial | C++ OpenMP-1 | C++ OpenMP-2 | C++ OpenMP-4 | C++ OpenMP-8 | C++ CUDA (GPU) | C++ cuBLAS (GPU) | C++ CUDA-mv (GPU) | PySCF-1 | PySCF-8 |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 13.32 | 11.20 | 5.95 | 3.25 | 1.90 | 1.94 | 3.09 | 2.13 | 6.75 | 6.81 |
| 1024 | 45.37 | 37.99 | 19.49 | 10.04 | 5.41 | 4.28 | 5.45 | 4.61 | 10.36 | 7.60 |
| 2048 | 166.55 | 138.98 | 70.13 | 35.56 | 18.48 | 4.55 | 5.29 | 5.69 | 28.42 | 10.80 |
| 4096 | 669.08 | 556.23 | 280.42 | 141.07 | 71.81 | 12.20 | 12.03 | 16.32 | 140.26 | 80.77 |
| 8192 | 2682.90 | 2236.55 | 1187.34 | 561.98 | 283.16 | 45.50 | 43.93 | 65.11 | 569.20 | 205.19 |
| 16384 | 10697.19 | 8917.52 | 4624.43 | 2379.30 | 1215.55 | 177.46 | 170.88 | 251.11 | 2231.12 | 1817.17 |

**Speedups vs C++ serial** ($n = 512 / 1024 / 2048 / 4096 / 8192 / 16384$):
- **C++ OpenMP-8:** 7.02× / 8.38× / 9.01× / 9.32× / 9.47× / 8.80×
- **C++ CUDA:** **6.87×** / **10.59×** / **36.58×** / **54.83×** / **58.97×** / **60.28×**
- **C++ cuBLAS:** **4.31×** / **8.32×** / **31.49×** / **55.63×** / **61.07×** / **62.60×**
- **C++ CUDA-matvec:** 6.27× / 9.84× / 29.26× / 40.99× / 41.21× / 42.60×
- **PySCF-8:** 1.96× / 5.97× / 15.42× / 8.28× / 13.07× / 5.89×

### Kernel profile breakdown (median ms and share of solve)

| Backend | $n$ | Total (ms) | `matvec` | `orthogonalize` | `project` | `eigensolve` | `ritz` | `precondition` | `other` |
|---|---|---|---|---|---|---|---|---|---|
| Serial | 512 | 13.32 | 12.78 (96%) | 0.12 (1%) | 0.10 (1%) | 0.22 (2%) | 0.06 (0%) | 0.02 (0%) | 0.03 (0%) |
| Serial | 1024 | 45.37 | 44.68 (98%) | 0.18 (0%) | 0.18 (0%) | 0.16 (0%) | 0.12 (0%) | 0.03 (0%) | 0.02 (0%) |
| Serial | 2048 | 166.55 | 165.55 (99%) | 0.31 (0%) | 0.21 (0%) | 0.08 (0%) | 0.20 (0%) | 0.13 (0%) | 0.07 (0%) |
| Serial | 4096 | 669.08 | 666.90 (100%) | 0.64 (0%) | 0.43 (0%) | 0.08 (0%) | 0.44 (0%) | 0.46 (0%) | 0.13 (0%) |
| Serial | 8192 | 2682.90 | 2678.40 (100%) | 1.28 (0%) | 0.85 (0%) | 0.08 (0%) | 0.86 (0%) | 1.14 (0%) | 0.28 (0%) |
| Serial | 16384 | 10697.19 | 10686.68 (100%) | 2.61 (0%) | 1.73 (0%) | 0.08 (0%) | 1.90 (0%) | 3.74 (0%) | 0.45 (0%) |
| OpenMP-8 | 512 | 1.90 | 1.37 (72%) | 0.12 (6%) | 0.10 (5%) | 0.22 (11%) | 0.06 (3%) | 0.02 (1%) | 0.01 (1%) |
| OpenMP-8 | 1024 | 5.41 | 4.73 (87%) | 0.18 (3%) | 0.18 (3%) | 0.16 (3%) | 0.12 (2%) | 0.03 (1%) | 0.02 (0%) |
| OpenMP-8 | 2048 | 18.48 | 17.47 (95%) | 0.31 (2%) | 0.21 (1%) | 0.08 (0%) | 0.20 (1%) | 0.10 (1%) | 0.11 (1%) |
| OpenMP-8 | 4096 | 71.81 | 69.71 (97%) | 0.63 (1%) | 0.43 (1%) | 0.08 (0%) | 0.43 (1%) | 0.39 (1%) | 0.14 (0%) |
| OpenMP-8 | 8192 | 283.16 | 278.79 (98%) | 1.28 (0%) | 0.86 (0%) | 0.08 (0%) | 0.86 (0%) | 0.99 (0%) | 0.29 (0%) |
| OpenMP-8 | 16384 | 1215.55 | 1205.30 (99%) | 2.60 (0%) | 1.72 (0%) | 0.08 (0%) | 1.86 (0%) | 3.81 (0%) | 0.19 (0%) |
| CUDA | 512 | 1.94 | 0.13 (7%) | 0.52 (27%) | 0.08 (4%) | 0.25 (13%) | 0.11 (6%) | 0.00 (0%) | 0.85 (44%) |
| CUDA | 1024 | 4.28 | 0.23 (5%) | 0.49 (12%) | 0.08 (2%) | 0.20 (5%) | 0.11 (3%) | 0.00 (0%) | 3.18 (74%) |
| CUDA | 2048 | 4.55 | 0.54 (12%) | 0.47 (10%) | 0.06 (1%) | 0.10 (2%) | 0.08 (2%) | 0.00 (0%) | 3.30 (72%) |
| CUDA | 4096 | 12.20 | 1.15 (9%) | 0.57 (5%) | 0.07 (1%) | 0.11 (1%) | 0.08 (1%) | 0.00 (0%) | 10.22 (84%) |
| CUDA | 8192 | 45.50 | 3.29 (7%) | 0.65 (1%) | 0.09 (0%) | 0.10 (0%) | 0.08 (0%) | 0.00 (0%) | 41.28 (91%) |
| CUDA | 16384 | 177.46 | 12.13 (7%) | 0.88 (0%) | 0.14 (0%) | 0.10 (0%) | 0.09 (0%) | 0.00 (0%) | 164.11 (92%) |
| cuBLAS | 512 | 3.09 | 0.09 (3%) | 1.62 (52%) | 0.12 (4%) | 0.26 (9%) | 0.15 (5%) | 0.00 (0%) | 0.85 (27%) |
| cuBLAS | 1024 | 5.45 | 0.09 (2%) | 1.51 (28%) | 0.12 (2%) | 0.20 (4%) | 0.16 (3%) | 0.00 (0%) | 3.38 (62%) |
| cuBLAS | 2048 | 5.29 | 0.14 (3%) | 1.43 (27%) | 0.08 (2%) | 0.11 (2%) | 0.11 (2%) | 0.00 (0%) | 3.42 (65%) |
| cuBLAS | 4096 | 12.03 | 0.31 (3%) | 1.43 (12%) | 0.09 (1%) | 0.11 (1%) | 0.11 (1%) | 0.00 (0%) | 9.98 (83%) |
| cuBLAS | 8192 | 43.93 | 0.98 (2%) | 1.47 (3%) | 0.10 (0%) | 0.10 (0%) | 0.11 (0%) | 0.00 (0%) | 41.16 (94%) |
| cuBLAS | 16384 | 170.88 | 3.84 (2%) | 1.42 (1%) | 0.09 (0%) | 0.11 (0%) | 0.12 (0%) | 0.00 (0%) | 165.30 (97%) |
| CUDA-matvec | 512 | 2.13 | 1.09 (51%) | 0.12 (5%) | 0.10 (5%) | 0.22 (10%) | 0.06 (3%) | 0.02 (1%) | 0.53 (25%) |
| CUDA-matvec | 1024 | 4.61 | 0.75 (16%) | 0.18 (4%) | 0.18 (4%) | 0.17 (4%) | 0.12 (3%) | 0.03 (1%) | 3.17 (69%) |
| CUDA-matvec | 2048 | 5.69 | 0.58 (10%) | 0.31 (5%) | 0.21 (4%) | 0.08 (1%) | 0.18 (3%) | 0.07 (1%) | 4.28 (75%) |
| CUDA-matvec | 4096 | 16.32 | 1.24 (8%) | 0.63 (4%) | 0.42 (3%) | 0.08 (0%) | 0.36 (2%) | 0.15 (1%) | 13.44 (82%) |
| CUDA-matvec | 8192 | 65.11 | 4.22 (6%) | 1.25 (2%) | 0.84 (1%) | 0.08 (0%) | 0.70 (1%) | 0.42 (1%) | 57.59 (88%) |
| CUDA-matvec | 16384 | 251.11 | 15.25 (6%) | 2.51 (1%) | 1.69 (1%) | 0.07 (0%) | 1.55 (1%) | 1.30 (1%) | 228.73 (91%) |

**Correctness across all benchmark runs:**
- Every solve converged (`exit = 0`); all four PySCF convergence flags were `True`.
- Independent max residual $\le 8.309 \times 10^{-9}$ ($\le 8.037 \times 10^{-9}$ for C++ / GPU), max $|\lambda - \text{eigvalsh}| \le 2.259 \times 10^{-12}$ (occurring at $n = 8192$), and $\|X^T X - I\|_F \le 2.380 \times 10^{-13}$.
- C++ OpenMP eigenvalues were bitwise identical (`0.000e+00`) to serial across all sizes; C++ CUDA and `cuda_matvec` matched serial within `8.882e-16` (`0.000e+00` for `cuda` at all $n \ge 2048$), and `cublas` matched serial within `1.332e-15`.

**Performance analysis:**
- **GPU scaling up to $n = 16384$:** GPU-resident `Backend::CUDA` and `Backend::cuBLAS` reach **60.28×** (`177.46 ms`) and **62.60×** (`170.88 ms`) speedup over C++ serial (`10697.19 ms`) at $n = 16384$, outperforming both OpenMP-8 (`1215.55 ms`, 8.80×) and PySCF-8 (`1817.17 ms`, 5.89×) across all $n \ge 1024$.
- **Custom CUDA vs cuBLAS:** Custom `Backend::CUDA` is faster at smaller sizes (`1.94 ms` vs `3.09 ms` at $n = 512$; `4.55 ms` vs `5.29 ms` at $n = 2048$) because fused custom kernels avoid cuBLAS dispatch overhead in `orthogonalize` (`0.47–0.52 ms` vs `1.43–1.62 ms`). At $n \ge 4096$, `Backend::cuBLAS` pulls slightly ahead (`170.88 ms` vs `177.46 ms` at $n = 16384$) thanks to its faster `cublasDgemm` `matvec` (`3.84 ms` vs `12.13 ms` at $n = 16384$).
- **GPU-resident vs `cuda_matvec`:** Keeping the subspace on the GPU saves both PCIe transfers and CPU subspace work, making `cuda` (`177.46 ms`) and `cublas` (`170.88 ms`) ~1.42–1.47× faster than `cuda_matvec` (`251.11 ms`) at $n = 16384$.
- **Dominance of host-device transfer (`other`):** At $n = 16384$, `other` (one-time host-to-device transfer of the ~2 GB dense matrix $A$, allocation, and synchronization) accounts for `164.11 ms` (92%) in `cuda` and `165.30 ms` (97%) in `cublas`, capping end-to-end speedup even though `cublas` accelerates the `matvec` kernel itself by ~2,783× (`10686.68 ms` to `3.84 ms`).
- **C++ vs PySCF iteration count:** C++ converges in 3–4 iterations (12–15 matvecs) without restarting, whereas PySCF `davidson1` (default `max_space=12`, effective space 24) restarts once and takes 10–12 iterations (29–32 matvecs).

**Thread settings and affinity:**
- All runs set `OMP_PLACES=cores` and `OMP_PROC_BIND=close`, with `BLAS threads = 1` for C++ runs and matching run threads (`1` or `8`) for PySCF runs.
- C++ OpenMP threads are pinned one per physical core.
- PySCF runs set `OMP_NUM_THREADS` and BLAS thread counts to 1 or 8; `libgomp` pins the main Python thread while worker threads run across allowed CPUs (`{'0,64': 1, '0-127': 14}`).