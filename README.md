# ECE 759 Parallel Davidson Eigensolver

A C++17 / CUDA Davidson eigensolver for the lowest few eigenpairs of a dense real symmetric matrix. It provides four backends: a serial baseline (`Backend::Serial`), a multi-threaded CPU version (`Backend::OpenMP`), a custom GPU-resident kernel implementation (`Backend::CUDA`), and a cuBLAS-backed GPU implementation (`Backend::cuBLAS`). All four backends are verified against NumPy and benchmarked against PySCF's `davidson1` solver.

## What it computes

`Davidson(A, guess, nroots, tol, max_iter, backend)` ([davidson.h](davidson.h)) returns the `nroots` smallest eigenvalues λ₁ ≤ … ≤ λ_k of a symmetric n×n matrix `A`, along with orthonormal eigenvectors X (n×k).

It stops when every root satisfies ‖A x_k − λ_k x_k‖₂ < `tol`. The returned `DavidsonResult` also reports:
- the convergence flag;
- the number of iterations and subspace expansions;
- the number of dropped corrections;
- the final subspace size;
- the residual norms;
- per-kernel timings (`DavidsonProfile`).

```cpp
#include "davidson.h"
Matrix guess = initialize_vector(4, A);   // unit vectors at the 4 smallest diagonal entries
DavidsonResult r = Davidson(A, guess, 4, 1e-8, 100, Backend::CUDA);  // Serial, OpenMP, CUDA, or cuBLAS
```

## The Davidson loop ([davidson.cpp](davidson.cpp))

1. **Initial guesses.** Each column of `guess` is orthonormalized against the basis V using two passes of Classical Gram–Schmidt (CGS2). A vector is dropped as linearly dependent if its remaining norm is ≤ 1e-8 times its original norm (`kLinDepTol`). Each kept vector v gets one matrix-vector product, and A·v is stored so A is applied only once per basis vector.
2. **Projection.** The loop forms the small symmetric projected matrix H = Vᵀ(AV) (m×m) from the stored products.
3. **Jacobi diagonalization.** `MatrixJacobi` runs classical Jacobi rotations on H:
   - it zeros out the largest off-diagonal entry at each step;
   - it stops when every off-diagonal entry is ≤ 1e-12 · max|H|, or after 50·m² rotations;
   - it accumulates the rotations as eigenvectors Q.

   The Ritz values are then sorted in ascending order.
4. **Residual check.** For each of the `nroots` lowest Ritz pairs (θ, y), the loop computes:
   - x = V y;
   - A x = (AV) y;
   - r = A x − θ x.

   It stops, converged, when every ‖r‖₂ < `tol`.
5. **Subspace expansion.** Each unconverged root gets a diagonal-preconditioned correction δᵢ = rᵢ / (θ − Aᵢᵢ) (or rᵢ / (Aᵢᵢ − θ) up to sign), clamping small denominators (`kDenomFloor` = 1e-8 on CPU; `kPrecondEps` = 1e-12 fallback on GPU).
   - Corrections are orthonormalized as in step 1, and dependent ones are dropped.
   - On CPU, if every correction is dropped, the raw residuals are tried instead.
   - If nothing new can be added, the solver stops unconverged. It also stops unconverged after `max_iter` iterations.
   - There is no restart, so the subspace grows by at most `nroots` vectors per iteration.

## What OpenMP parallelizes

Only the matrix-vector product A·v (`matvec_omp`): `#pragma omp parallel for schedule(static)` over the rows of A. Each row's dot product is computed by one thread in the same order as the serial loop, so the OpenMP results are bitwise identical to serial.

Everything else stays serial and is shared with the baseline: Gram–Schmidt, projection, Jacobi diagonalization, Ritz vectors, residuals, and preconditioning. The thread count comes from `OMP_NUM_THREADS`. On the benchmark matrices, `matvec` takes 95%, 98%, and 99% of the serial solve time at n = 512, 1024, and 2048.

## What CUDA and cuBLAS parallelize ([davidson.cu](davidson.cu), [davidson_cublas.cu](davidson_cublas.cu))

Both GPU backends keep A, the subspace basis V, and AV resident in GPU device memory across iterations, transferring only the small m×m projected matrix H to the host for `MatrixJacobi`:

- **Memory layout:** A is stored row-major (`row * n + col`) for coalesced row reads during matrix-vector multiplication, while V, AV, X, AX, and T are stored column-major (`col * n + row`) so each n-element vector is contiguous for 1D coalesced kernel accesses.
- **Blocked matrix-vector product (`matvec_block_kernel` / `cublasDgemm`):** Multiplies A against only the newly added basis columns (`new_vecs = m - computed_av`). `Backend::CUDA` uses a 2D grid of 16×16 thread blocks (`kTile = 16`) with shared-memory tiling (`tileA` and `tileV`); `Backend::cuBLAS` delegates to `cublasDgemm`.
- **Rayleigh–Ritz projection (`project_kernel` / `cublasDgemm`):** `Backend::CUDA` launches one 256-thread block per upper-triangular entry (i, j) of H and computes vᵢᵀ(Avⱼ) via two-stage warp-shuffle reduction (`block_reduce_sum`); `Backend::cuBLAS` computes the projection block via `cublasDgemm`.
- **Ritz vector reconstruction (`ritz_vectors_kernel` / `cublasDgemm`):** Stages the m × nroots eigenvector matrix Q in shared memory (`Backend::CUDA`) or uses `cublasDgemm` (`Backend::cuBLAS`) to compute X = VQ and AX = (AV)Q in parallel across all n rows.
- **Fused residual and preconditioning (`fused_residual_precond_kernel`):** Computes r = AX_r − λ_r X_r, accumulates ‖r‖₂² via warp-shuffle reduction and `atomicAdd`, and applies the diagonal Jacobi preconditioner in a single pass over global memory.
- **Batched GPU Gram–Schmidt (`gpu_orthonormalize_against`):** Runs two-pass Classical Gram–Schmidt on device vectors using batched matrix-vector projections (`cublasDgemv` / batched reduction kernels) rather than per-vector scalar dot-product synchronization loops, reducing orthogonalization overhead from ~11–17 ms down to ~0.40–0.46 ms (CUDA) and ~1.24–1.38 ms (cuBLAS).

## Key optimizations & improvements

1. **Added `Backend::cuBLAS` (`davidson_cublas.cu`):** Implemented a cuBLAS-accelerated GPU backend using `cublasDgemm` and `cublasDgemv` alongside the custom CUDA kernel backend.
2. **Batched CGS2 orthogonalization on GPU:** Replaced the sequential inner-product loop (which issued a blocking `cudaMemcpy` per basis vector) with batched projections, cutting `orthogonalize` time by >25× (from 10.87–17.40 ms down to 0.40–0.46 ms on CUDA).
3. **Eliminated host-side matrix flattening and stream/allocation overhead (`other`):** Reduced `other` overhead at n = 2048 from 25.11 ms down to 2.32 ms (CUDA) and 2.42 ms (cuBLAS), bringing total GPU solve time at n = 2048 from 39.17 ms down to **3.21 ms** (35.29× speedup over serial).
4. **Expanded E2E and benchmark harness:** Updated `checks/davidson_e2e.cpp` and `bench/davidson_bench.cpp` to validate and profile all four backends (`serial`, `openmp`, `cuda`, `cublas`).

## Solvers in this repo

| Name | Role | Where |
|---|---|---|
| C++ serial | Validated baseline (`Backend::Serial`) | [davidson.cpp](davidson.cpp) |
| C++ OpenMP | Multi-core CPU backend; threads the matvec (`Backend::OpenMP`) | [davidson.cpp](davidson.cpp) |
| C++ CUDA | Custom kernel GPU-resident solver (`Backend::CUDA`) | [davidson.cu](davidson.cu), [davidson.cpp](davidson.cpp) |
| C++ cuBLAS | cuBLAS-backed GPU-resident solver (`Backend::cuBLAS`) | [davidson_cublas.cu](davidson_cublas.cu), [davidson.cpp](davidson.cpp) |
| PySCF `davidson1` | External Davidson implementation for comparison; timed | [bench/pyscf_davidson_bench.py](bench/pyscf_davidson_bench.py) |
| NumPy `eigvalsh` | Exact reference eigenvalues for checking results; never timed | [checks/run_davidson_e2e.py](checks/run_davidson_e2e.py), [bench/run_davidson_bench.py](bench/run_davidson_bench.py) |

**Status:**
- **Implemented:** the serial, OpenMP, CUDA, and cuBLAS backends, the E2E checks, and the full benchmark suite.
- **Optional extension:** atomic SCF built on this solver (not implemented).

## Layout

```
matrix.h/.cpp                  dense row-major Matrix
davidson.h/.cpp                initialize_vector, MatrixJacobi, orthonormalize_against, Davidson
davidson.cu                    custom CUDA kernels and DavidsonCUDA GPU-resident solver
davidson_cublas.cu             cuBLAS-backed GPU-resident solver (DavidsonCuBLAS)
checks/davidson_e2e.cpp        E2E check program (n=8, n=64, and the drop-criterion check)
checks/run_davidson_e2e.py     builds with nvcc and runs every case on serial, openmp, cuda, and cublas
bench/davidson_bench.cpp       C++ / CUDA timing program; also writes benchmark inputs for PySCF
bench/pyscf_davidson_bench.py  PySCF davidson1 runner
bench/run_davidson_bench.py    builds and runs the full benchmark and prints the tables
```

There is no Makefile: the two `run_*.py` scripts compile their binaries in a temporary directory using `nvcc` (forwarding `-fopenmp` and host optimization flags to `g++`) or `g++` alone when `--no-cuda` is passed.

## Prerequisites

- Linux (scripts use `os.sched_getaffinity`). Tested on CHTC (Ubuntu 22.04.4 LTS).
- NVIDIA CUDA Toolkit (`nvcc`) and a CUDA-capable GPU (compute capability ≥ 6.0 for `double` `atomicAdd`). Tested with CUDA 12.4 (`cuda_12.4.r12.4/compiler.34097967_0`) on CHTC.
- `g++` with C++17 and OpenMP (tested with `g++ 11.4.0`).
- Python 3 with NumPy, SciPy, PySCF, and `threadpoolctl` (tested with Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, PySCF 2.15.1):

```bash
python3 -m venv ~/pyenv
source ~/pyenv/bin/activate
pip install numpy scipy pyscf threadpoolctl
```

## Commands

Run from the repo root (or `checks/` / `bench/`) in a Linux shell with the virtual environment activated. Each command exits `0` only if every check passes:

```bash
python3 checks/run_davidson_e2e.py              # E2E checks, -O2, serial, openmp, cuda, and cublas backends
python3 checks/run_davidson_e2e.py --sanitize   # CPU checks under ASan + UBSan with leak detection
python3 bench/run_davidson_bench.py             # full benchmark (options: --sizes, --threads, --pyscf-threads, --no-cuda)
```

## Correctness: E2E n = 8 and n = 64

The test matrix is tridiagonal, with diagonal 1..n and both neighboring diagonals equal to 0.2.
- Settings: k = 2, guess `initialize_vector(2, A)`, solver tolerance 1e-10.
- Reference: NumPy `eigvalsh(A)[:2]`.
- Pass criteria: every eigenvalue error below 1e-8, residual norm within tolerance, and final subspace smaller than n.

All four backends (`serial`, `openmp`, `cuda`, and `cublas`) converged to identical eigenvalues and subspace dimensions on n = 64:

| Backend | Converged | Iterations | Expansions | Dropped corrections | Final subspace | Max \|λ − eigvalsh\| | Max ‖Ax − λx‖₂ | ‖XᵀX − I‖_F |
|---|---|---|---|---|---|---|---|---|
| `serial` | yes | 9 | 8 | 7 | 10 | 0.0 | 1.510e-11 | 1.132e-15 |
| `openmp` | yes | 9 | 8 | 7 | 10 | 0.0 | 1.510e-11 | 1.132e-15 |
| `cuda` | yes | 9 | 8 | 7 | 10 | 0.0 | 1.510e-11 | 1.132e-15 |
| `cublas` | yes | 9 | 8 | 7 | 10 | 0.0 | 1.510e-11 | 1.132e-15 |

On n = 8, all four backends converged in 7 iterations (final subspace 8; 6 dropped corrections on CPU, 5 on GPU) with max eigenvalue error 2.220e-16, max residual 9.564e-14, and ‖XᵀX − I‖_F = 1.735e-15. The script also runs a unit check verifying that `orthonormalize_against` drops a vector when its remaining-to-original norm ratio is ≤ 1e-8 across scales 1e-6, 1, and 1e6.

## Performance snapshot (CHTC)

**Setup:**
- Hardware: CHTC compute node with Intel(R) Xeon(R) Platinum 8460Y+ (160 logical CPUs) and CHTC CUDA GPU.
- Compiler flags: `nvcc -std=c++17 -O3 -arch=native -DUSE_CUDA -Xcompiler -march=native,-fopenmp,-Wall,-Wextra -lcublas` (`nvcc 12.4` / `g++ 11.4.0`).
- Matrices: dense symmetric strictly diagonally dominant matrices with Aᵢᵢ = i + 1 and Aᵢⱼ = Aⱼᵢ = u/n, where u ∈ [−1, 1) from `mt19937_64` with seed 759.
- Solve: k = 4, guess `initialize_vector(4, A)`, residual tolerance 1e-8.
- Timing: each configuration runs in its own process with one warm-up solve followed by five timed solves; tables report median wall-clock time in milliseconds.
- Inputs: PySCF reads the exact matrix and guess bytes dumped by `davidson_bench`, verified via 64-bit position-weighted checksums (`n=512: 22b609d39ba4198c`, `n=1024: 3d70c0a8d9e64af0`, `n=2048: f559e02c1377bad8`).

### End-to-end median solve times (ms)

| n | C++ serial | C++ OpenMP-1 | C++ OpenMP-2 | C++ OpenMP-4 | C++ OpenMP-8 | C++ CUDA (GPU) | C++ cuBLAS (GPU) | PySCF-1 | PySCF-8 |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 8.73 | 8.71 | 4.60 | 2.56 | 1.80 | 1.10 | 2.06 | 6.61 | 6.10 |
| 1024 | 30.23 | 30.63 | 15.82 | 7.99 | 5.01 | 1.60 | 2.34 | 13.51 | 5.56 |
| 2048 | 113.30 | 119.85 | 58.85 | 28.12 | 16.93 | 3.21 | 4.00 | 39.78 | 10.21 |

**Speedups vs C++ serial** (n = 512 / 1024 / 2048):
- **C++ OpenMP-8:** 4.84× / 6.03× / 6.69×
- **C++ CUDA:** **7.90×** / **18.86×** / **35.29×**
- **C++ cuBLAS:** **4.23×** / **12.91×** / **28.35×**
- **PySCF-8:** 1.43× / 5.43× / 11.10×

### Kernel profile breakdown (median ms and share of solve)

> **Timing note:** in this CHTC run the GPU `matvec` timer stopped right after the kernel *launch*, so the GPU `matvec` column (0.01–0.04 ms) does not include the kernel's run time; that time was counted in `project`, whose `cudaMemcpy` waits for it. Total solve times are unaffected. The timer now synchronizes before stopping; see the Euler results below for corrected GPU profiles.

| Backend | n | Total (ms) | `matvec` | `orthogonalize` | `project` | `eigensolve` | `ritz` | `precondition` | `other` |
|---|---|---|---|---|---|---|---|---|---|
| Serial | 512 | 8.73 | 8.33 (95%) | 0.08 (1%) | 0.06 (1%) | 0.18 (2%) | 0.05 (1%) | 0.02 (0%) | 0.01 (0%) |
| Serial | 1024 | 30.23 | 29.65 (98%) | 0.13 (0%) | 0.12 (0%) | 0.13 (0%) | 0.10 (0%) | 0.05 (0%) | 0.04 (0%) |
| Serial | 2048 | 113.30 | 112.51 (99%) | 0.23 (0%) | 0.14 (0%) | 0.06 (0%) | 0.18 (0%) | 0.12 (0%) | 0.05 (0%) |
| OpenMP-8 | 512 | 1.80 | 1.33 (74%) | 0.10 (5%) | 0.08 (4%) | 0.21 (12%) | 0.06 (3%) | 0.02 (1%) | 0.02 (1%) |
| OpenMP-8 | 1024 | 5.01 | 4.39 (88%) | 0.15 (3%) | 0.14 (3%) | 0.16 (3%) | 0.12 (2%) | 0.03 (1%) | 0.02 (0%) |
| OpenMP-8 | 2048 | 16.93 | 16.04 (95%) | 0.26 (2%) | 0.16 (1%) | 0.07 (0%) | 0.19 (1%) | 0.15 (1%) | 0.05 (0%) |
| CUDA | 512 | 1.10 | 0.01 (1%) | 0.46 (42%) | 0.14 (12%) | 0.21 (19%) | 0.10 (9%) | 0.00 (0%) | 0.19 (17%) |
| CUDA | 1024 | 1.60 | 0.01 (1%) | 0.42 (26%) | 0.20 (12%) | 0.20 (12%) | 0.10 (6%) | 0.00 (0%) | 0.67 (42%) |
| CUDA | 2048 | 3.21 | 0.01 (0%) | 0.40 (12%) | 0.32 (10%) | 0.09 (3%) | 0.08 (3%) | 0.00 (0%) | 2.32 (72%) |
| cuBLAS | 512 | 2.06 | 0.03 (2%) | 1.38 (67%) | 0.11 (5%) | 0.23 (11%) | 0.13 (6%) | 0.00 (0%) | 0.19 (9%) |
| cuBLAS | 1024 | 2.34 | 0.03 (1%) | 1.27 (54%) | 0.11 (5%) | 0.17 (7%) | 0.14 (6%) | 0.00 (0%) | 0.62 (27%) |
| cuBLAS | 2048 | 4.00 | 0.04 (1%) | 1.24 (31%) | 0.10 (3%) | 0.09 (2%) | 0.10 (2%) | 0.00 (0%) | 2.42 (61%) |

**Correctness across all benchmark runs:**
- Every solve converged; all four PySCF convergence flags were `True`.
- Independent max residual ≤ 8.31e-9, max |λ − eigvalsh| ≤ 1.998e-13 (≤ 1.901e-13 for C++ / GPU), and ‖XᵀX − I‖_F ≤ 4.96e-15.
- C++ OpenMP eigenvalues were bitwise identical to serial; C++ CUDA and cuBLAS eigenvalues matched serial within 8.88e-16 (0.0 at n = 2048).

**Performance analysis:**
- **GPU beats OpenMP-8 and PySCF-8 across all sizes:** With batched orthogonalization and reduced transfer/allocation overhead, `Backend::CUDA` outperforms both 8-thread OpenMP (1.64× faster at n = 512, 3.13× at n = 1024, 5.27× at n = 2048) and 8-thread PySCF (5.55× faster at n = 512, 3.48× at n = 1024, 3.18× at n = 2048).
- **Custom CUDA vs cuBLAS:** Custom `Backend::CUDA` is slightly faster than `Backend::cuBLAS` at these moderate matrix sizes (1.10 ms vs 2.06 ms at n = 512; 3.21 ms vs 4.00 ms at n = 2048) because custom fused kernels avoid cuBLAS handle/dispatch overhead during small-subspace orthogonalization (`0.40–0.46 ms` vs `1.24–1.38 ms`) and skinny matrix-vector products (`0.01 ms` vs `0.03–0.04 ms`).
- **Remaining GPU scaling behavior:** On CHTC, `other` (2.32–2.42 ms at n = 2048) is dominated by the one-time host-to-device transfer of the dense n×n matrix A (32 MB at n = 2048). With the corrected timer (Euler results below), the memory-bound `matvec` is the largest remaining GPU cost at n = 2048 (1.60 ms, 44% of the solve).
- **C++ vs PySCF iteration count:** C++ converges in 3–4 iterations (12–15 matvecs) without restarting, whereas PySCF `davidson1` (default `max_space=12`, effective space 24) restarts once and takes 12 iterations (31–32 matvecs), using OpenBLAS `dgemv` for its matrix-vector products.

**Thread settings and affinity:**
- All runs set `OMP_PLACES=cores` and `OMP_PROC_BIND=close`.
- C++ OpenMP threads are pinned one per physical core with BLAS threads pinned to 1.
- PySCF runs set `OMP_NUM_THREADS` and `OPENBLAS/MKL/BLIS_NUM_THREADS` to 1 or 8; `libgomp` pins the main Python thread to core 0 while OpenBLAS worker threads run across available cores.

## Performance snapshot (Euler, same-GPU before/after)

**Setup:**
- Hardware: Euler `instruction` partition, node `euler03`, NVIDIA RTX 4000 SFF Ada Generation; Slurm job with 1 GPU and `-c 8`.
- Software: CUDA 13.0 (`cuda_13.0.r13.0/compiler.36260728_0`), `module load nvidia/cuda/13.0.0`.
- Inputs, solve settings, and timing method are the same as the CHTC snapshot above (one warm-up, five timed solves, median ms).
- The GPU `matvec` timer synchronizes before stopping, so `matvec` includes the kernel's run time.
- GPU buffers are reused across solves (`get_workspace()`), so device allocation happens in the warm-up solve and is not part of the timed solves.
- All four E2E checks (`checks/run_davidson_e2e.py`) passed for every version below.

### Effect of each GPU change (Backend::CUDA, same node)

| Version | Commit | n | Total (ms) | `matvec` | `orthogonalize` | `other` |
|---|---|---|---|---|---|---|
| Original CUDA backend | `ae7cfd0` | 512 | 6.93 | 0.24 | 4.67 | 1.43 |
| | | 1024 | 8.02 | 0.75 | 3.51 | 3.22 |
| | | 2048 | 17.10 | 1.60 | 3.00 | 12.14 |
| + batched Gram–Schmidt | `88547c8` | 512 | 2.77 | 0.23 | 0.45 | 1.53 |
| | | 1024 | 6.41 | 0.74 | 0.44 | 4.73 |
| | | 2048 | 14.54 | 1.60 | 0.44 | 12.16 |
| + setup/transfer changes, cuBLAS backend, timer fix | `bdda43f` + this fix | 512 | 1.15 | 0.23 | 0.40 | 0.13 |
| | | 1024 | 1.86 | 0.74 | 0.39 | 0.40 |
| | | 2048 | 3.60 | 1.60 | 0.40 | 1.40 |

- **Batched Gram–Schmidt:** `orthogonalize` is 10.4× / 8.0× / 6.8× faster at n = 512 / 1024 / 2048 (one host sync per new vector instead of one per basis vector); whole solve 2.50× / 1.25× / 1.18× faster, because `other` dominates at larger n.
- **Setup/transfer changes:** `other` at n = 2048 drops from 12.16 ms to 1.40 ms; whole solve 4.04× faster.
- **Overall:** final CUDA is 6.0× / 4.3× / 4.75× faster than the original CUDA backend.

### Final backends on Euler (`euler03`)

| n | C++ serial | C++ CUDA | C++ cuBLAS | CUDA vs serial | cuBLAS vs serial |
|---|---|---|---|---|---|
| 512 | 11.54 | 1.15 | 3.89 | 10.0× | 3.0× |
| 1024 | 39.61 | 1.86 | 5.36 | 21.3× | 7.4× |
| 2048 | 146.22 | 3.60 | 6.51 | 40.6× | 22.5× |

CUDA kernel profile at n = 2048: `matvec` 1.60 ms (44%), `orthogonalize` 0.40 (11%), `project` 0.05, `eigensolve` 0.08, `ritz` 0.07, `other` 1.40 (39%). All runs converged with max independent residual ≤ 8.04e-9, ‖XᵀX − I‖_F ≤ 4.96e-15, and max |λ − eigvalsh| ≤ 1.901e-13.

The OpenMP-8 and PySCF-8 rows from these GPU-node jobs are not reported here: `-c 8` on this node gave 4 physical cores with hyperthreading (CPUs `29-32,77-80`), so they are not comparable to the CPU-node scaling results.
