#include "davidson.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err));                             \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t stat = (call);                                          \
        if (stat != CUBLAS_STATUS_SUCCESS) {                                   \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__,         \
                         __LINE__, static_cast<int>(stat));                    \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace {

constexpr int kBlockSize = 256;
constexpr double kPrecondEps = 1e-12;

using Clock = std::chrono::steady_clock;
double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct CublasWorkspace {
    cublasHandle_t handle = nullptr;
    size_t cap_A = 0;
    size_t cap_diag = 0;
    size_t cap_sub = 0;
    size_t cap_roots = 0;
    size_t cap_H = 0;
    size_t cap_Q = 0;
    size_t cap_work = 0;

    double* d_A = nullptr;
    double* d_diagA = nullptr;
    double* d_V = nullptr;
    double* d_AV = nullptr;
    double* d_X = nullptr;
    double* d_AX = nullptr;
    double* d_R = nullptr;
    double* d_T = nullptr;
    double* d_H = nullptr;
    double* d_Q = nullptr;
    double* d_norm_sq = nullptr;
    double* d_work = nullptr;

    void ensure(int n, int max_subspace, int nroots) {
        if (!handle) {
            CUBLAS_CHECK(cublasCreate(&handle));
        }
        size_t req_A = static_cast<size_t>(n) * n;
        size_t req_diag = static_cast<size_t>(n);
        size_t req_sub = static_cast<size_t>(max_subspace) * n;
        size_t req_roots = static_cast<size_t>(nroots) * n;
        size_t req_H = static_cast<size_t>(max_subspace) * max_subspace;
        size_t req_Q = static_cast<size_t>(max_subspace) * nroots;
        size_t req_work = static_cast<size_t>(max_subspace + 2);

        if (req_A > cap_A) {
            cudaFree(d_A);
            CUDA_CHECK(cudaMalloc(&d_A, req_A * sizeof(double)));
            cap_A = req_A;
        }
        if (req_diag > cap_diag) {
            cudaFree(d_diagA);
            CUDA_CHECK(cudaMalloc(&d_diagA, req_diag * sizeof(double)));
            cap_diag = req_diag;
        }
        if (req_sub > cap_sub) {
            cudaFree(d_V);
            cudaFree(d_AV);
            CUDA_CHECK(cudaMalloc(&d_V, req_sub * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_AV, req_sub * sizeof(double)));
            cap_sub = req_sub;
        }
        if (req_roots > cap_roots) {
            cudaFree(d_X);
            cudaFree(d_AX);
            cudaFree(d_R);
            cudaFree(d_T);
            cudaFree(d_norm_sq);
            CUDA_CHECK(cudaMalloc(&d_X, req_roots * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_AX, req_roots * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_R, req_roots * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_T, req_roots * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_norm_sq, static_cast<size_t>(nroots) * sizeof(double)));
            cap_roots = req_roots;
        }
        if (req_H > cap_H) {
            cudaFree(d_H);
            CUDA_CHECK(cudaMalloc(&d_H, req_H * sizeof(double)));
            cap_H = req_H;
        }
        if (req_Q > cap_Q) {
            cudaFree(d_Q);
            CUDA_CHECK(cudaMalloc(&d_Q, req_Q * sizeof(double)));
            cap_Q = req_Q;
        }
        if (req_work > cap_work) {
            cudaFree(d_work);
            CUDA_CHECK(cudaMalloc(&d_work, req_work * sizeof(double)));
            cap_work = req_work;
        }
    }

    ~CublasWorkspace() {
        if (handle) cublasDestroy(handle);
        cudaFree(d_A);
        cudaFree(d_diagA);
        cudaFree(d_V);
        cudaFree(d_AV);
        cudaFree(d_X);
        cudaFree(d_AX);
        cudaFree(d_R);
        cudaFree(d_T);
        cudaFree(d_H);
        cudaFree(d_Q);
        cudaFree(d_norm_sq);
        cudaFree(d_work);
    }
};

CublasWorkspace& get_cublas_workspace() {
    static CublasWorkspace ws;
    return ws;
}

__device__ double block_reduce_sum(double val) {
    __shared__ double warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    if (lane == 0) warp_sums[warp_id] = val;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? warp_sums[lane] : 0.0;
    if (warp_id == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
    }
    return val;
}

__global__ void fused_residual_precond_kernel(const double* __restrict__ X,
                                              const double* __restrict__ AX,
                                              const double* __restrict__ diagA,
                                              double* __restrict__ R,
                                              double* __restrict__ T,
                                              double* __restrict__ d_norm_sq,
                                              const double* __restrict__ lambdas,
                                              int n) {
    int r = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t offset = static_cast<size_t>(r) * n + idx;
    double lambda = lambdas[r];
    double r_sq = 0.0;

    if (idx < n) {
        double res = AX[offset] - lambda * X[offset];
        R[offset] = res;
        r_sq = res * res;

        double denom = diagA[idx] - lambda;
        T[offset] = (fabs(denom) > kPrecondEps) ? (res / denom) : res;
    }

    double block_sum = block_reduce_sum(r_sq);
    if (threadIdx.x == 0 && block_sum > 0.0) {
        atomicAdd(&d_norm_sq[r], block_sum);
    }
}

// Two-pass classical Gram-Schmidt (CGS2) using cuBLAS Level-1 and Level-2 calls
bool cublas_orthonormalize_against(cublasHandle_t handle, const double* d_V,
                                   int m, double* d_v, double* d_coef, int n) {
    const double alpha = 1.0;
    const double beta = 0.0;
    const double neg_one = -1.0;

    double orig_norm = 0.0;
    CUBLAS_CHECK(cublasDnrm2(handle, n, d_v, 1, &orig_norm));
    if (!std::isfinite(orig_norm) || orig_norm <= 0.0) return false;

    if (m > 0) {
        for (int pass = 0; pass < 2; ++pass) {
            // coef = V^T * v  (m x n) * (n x 1)
            CUBLAS_CHECK(cublasDgemv(handle, CUBLAS_OP_T, n, m,
                                     &alpha, d_V, n, d_v, 1,
                                     &beta, d_coef, 1));
            // v = v - V * coef  (n x m) * (m x 1)
            CUBLAS_CHECK(cublasDgemv(handle, CUBLAS_OP_N, n, m,
                                     &neg_one, d_V, n, d_coef, 1,
                                     &alpha, d_v, 1));
        }
    }

    double new_norm = 0.0;
    CUBLAS_CHECK(cublasDnrm2(handle, n, d_v, 1, &new_norm));
    if (!std::isfinite(new_norm) || new_norm <= kLinDepTol * orig_norm) return false;

    double inv_norm = 1.0 / new_norm;
    CUBLAS_CHECK(cublasDscal(handle, n, &inv_norm, d_v, 1));
    return true;
}

}  // namespace

DavidsonResult DavidsonCuBLAS(const Matrix& A, const Matrix& guess, int nroots,
                              double tol, int max_iter) {
    DavidsonResult res;
    const int n = A.rows();
    const int k_init = guess.cols();
    const int max_subspace = std::min(n, k_init + max_iter * nroots);
    const double alpha = 1.0;
    const double beta = 0.0;

    CublasWorkspace& ws = get_cublas_workspace();
    ws.ensure(n, max_subspace, nroots);
    cublasHandle_t handle = ws.handle;

    double* d_A = ws.d_A;
    double* d_diagA = ws.d_diagA;
    double* d_V = ws.d_V;
    double* d_AV = ws.d_AV;
    double* d_X = ws.d_X;
    double* d_AX = ws.d_AX;
    double* d_R = ws.d_R;
    double* d_T = ws.d_T;
    double* d_H = ws.d_H;
    double* d_Q = ws.d_Q;
    double* d_norm_sq = ws.d_norm_sq;
    double* d_work = ws.d_work;

    std::vector<double> h_diagA(n);
    for (int i = 0; i < n; ++i) h_diagA[i] = A[i][i];

    if (n > 0) {
        CUDA_CHECK(cudaMemcpy(d_A, &A[0][0], static_cast<size_t>(n) * n * sizeof(double),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_diagA, h_diagA.data(), n * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    int init_cols = std::min(k_init, max_subspace);
    std::vector<double> h_guess_cm(static_cast<size_t>(init_cols) * n);
    for (int j = 0; j < init_cols; ++j) {
        for (int i = 0; i < n; ++i) {
            h_guess_cm[static_cast<size_t>(j) * n + i] = guess[i][j];
        }
    }
    if (init_cols > 0 && n > 0) {
        CUDA_CHECK(cudaMemcpy(d_V, h_guess_cm.data(), h_guess_cm.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    int m = 0;
    auto t0 = Clock::now();
    for (int j = 0; j < init_cols; ++j) {
        double* d_cand = d_V + static_cast<size_t>(j) * n;
        double* d_dest = d_V + static_cast<size_t>(m) * n;
        if (d_cand != d_dest) {
            CUDA_CHECK(cudaMemcpy(d_dest, d_cand, n * sizeof(double), cudaMemcpyDeviceToDevice));
        }
        if (cublas_orthonormalize_against(handle, d_V, m, d_dest, d_work, n)) {
            ++m;
        }
    }
    res.profile.orthogonalize += elapsed_sec(t0);

    int computed_av = 0;
    std::vector<double> h_H_buf;
    std::vector<double> h_Q_buf;
    std::vector<double> h_norm_sq(nroots, 0.0);
    res.eigenvalues.resize(nroots, 0.0);
    res.residual_norms.resize(nroots, 0.0);

    for (int iter = 0; iter < max_iter; ++iter) {
        if (m < nroots) break;
        res.iterations = iter + 1;
        res.subspace_size = m;

        // 1. Block matvec via cublasDgemm (symmetric row-major A == col-major A)
        int new_vecs = m - computed_av;
        if (new_vecs > 0) {
            t0 = Clock::now();
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     n, new_vecs, n,
                                     &alpha, d_A, n,
                                     d_V + static_cast<size_t>(computed_av) * n, n,
                                     &beta, d_AV + static_cast<size_t>(computed_av) * n, n));
            computed_av = m;
            // Wait for the matvec to finish so the timer measures its run time,
            // not just the asynchronous launch.
            CUDA_CHECK(cudaDeviceSynchronize());
            res.profile.matvec += elapsed_sec(t0);
        }

        // 2. Rayleigh-Ritz projection H = V^T * AV via cublasDgemm
        t0 = Clock::now();
        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 m, m, n,
                                 &alpha, d_V, n,
                                 d_AV, n,
                                 &beta, d_H, m));
        h_H_buf.resize(static_cast<size_t>(m) * m);
        CUDA_CHECK(cudaMemcpy(h_H_buf.data(), d_H, h_H_buf.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
        res.profile.project += elapsed_sec(t0);

        // 3. Host Jacobi diagonalization on small m x m matrix (col-major H)
        t0 = Clock::now();
        Matrix H_mat(m, m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                H_mat[i][j] = h_H_buf[j * m + i];

        Matrix Q_mat(m, m);
        MatrixJacobi(H_mat, 100 * m * m, &Q_mat);

        std::vector<int> order(m);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return H_mat[a][a] < H_mat[b][b]; });

        // Store Q column-major (m x nroots) for cublasDgemm
        h_Q_buf.resize(static_cast<size_t>(m) * nroots);
        for (int r = 0; r < nroots; ++r) {
            int col = order[r];
            res.eigenvalues[r] = H_mat[col][col];
            for (int k = 0; k < m; ++k) {
                h_Q_buf[r * m + k] = Q_mat[k][col];
            }
        }
        CUDA_CHECK(cudaMemcpy(d_norm_sq, res.eigenvalues.data(), nroots * sizeof(double),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Q, h_Q_buf.data(), h_Q_buf.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
        res.profile.eigensolve += elapsed_sec(t0);

        // 4. Ritz vectors (X = V * Q, AX = AV * Q) + batched residuals
        t0 = Clock::now();
        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, nroots, m,
                                 &alpha, d_V, n,
                                 d_Q, m,
                                 &beta, d_X, n));
        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, nroots, m,
                                 &alpha, d_AV, n,
                                 d_Q, m,
                                 &beta, d_AX, n));

        int grid1d = (n + kBlockSize - 1) / kBlockSize;
        CUDA_CHECK(cudaMemcpy(d_work, d_norm_sq, nroots * sizeof(double),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(d_norm_sq, 0, nroots * sizeof(double)));

        dim3 res_grid(grid1d, nroots);
        fused_residual_precond_kernel<<<res_grid, kBlockSize>>>(
            d_X, d_AX, d_diagA, d_R, d_T, d_norm_sq, d_work, n);

        CUDA_CHECK(cudaMemcpy(h_norm_sq.data(), d_norm_sq, nroots * sizeof(double),
                              cudaMemcpyDeviceToHost));

        bool all_converged = true;
        for (int r = 0; r < nroots; ++r) {
            res.residual_norms[r] = std::sqrt(h_norm_sq[r]);
            if (res.residual_norms[r] >= tol) {
                all_converged = false;
            }
        }
        res.profile.ritz += elapsed_sec(t0);
        if (all_converged) {
            res.converged = true;
            break;
        }

        // 5. Subspace expansion with raw-residual fallback
        t0 = Clock::now();
        int added = 0;
        for (int r = 0; r < nroots && m < max_subspace; ++r) {
            if (res.residual_norms[r] < tol) continue;

            double* d_dest = d_V + static_cast<size_t>(m) * n;
            CUDA_CHECK(cudaMemcpy(d_dest, d_T + static_cast<size_t>(r) * n,
                                  n * sizeof(double), cudaMemcpyDeviceToDevice));

            if (cublas_orthonormalize_against(handle, d_V, m, d_dest, d_work, n)) {
                ++m;
                ++added;
            } else {
                ++res.dropped_corrections;
            }
        }

        if (added == 0) {
            for (int r = 0; r < nroots && m < max_subspace; ++r) {
                if (res.residual_norms[r] < tol) continue;

                double* d_dest = d_V + static_cast<size_t>(m) * n;
                CUDA_CHECK(cudaMemcpy(d_dest, d_R + static_cast<size_t>(r) * n,
                                      n * sizeof(double), cudaMemcpyDeviceToDevice));

                if (cublas_orthonormalize_against(handle, d_V, m, d_dest, d_work, n)) {
                    ++m;
                    ++added;
                }
            }
        }
        res.profile.orthogonalize += elapsed_sec(t0);

        if (added == 0) break;
        ++res.expansions;
    }

    res.eigenvectors = Matrix(n, nroots);
    std::vector<double> h_X(static_cast<size_t>(nroots) * n);
    if (n > 0 && nroots > 0) {
        CUDA_CHECK(cudaMemcpy(h_X.data(), d_X, h_X.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
        for (int r = 0; r < nroots; ++r) {
            for (int i = 0; i < n; ++i) {
                res.eigenvectors[i][r] = h_X[static_cast<size_t>(r) * n + i];
            }
        }
    }

    return res;
}
