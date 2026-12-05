#include "davidson.h"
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

namespace {

constexpr int kTile = 16;
constexpr int kBlockSize = 256;
constexpr double kPrecondEps = 1e-12;

using Clock = std::chrono::steady_clock;
double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Persistent device workspace to avoid repeated cudaMalloc/cudaFree across calls
struct GpuWorkspace {
    size_t cap_A = 0;
    size_t cap_diag = 0;
    size_t cap_sub = 0;
    size_t cap_roots = 0;
    size_t cap_H = 0;
    size_t cap_Q = 0;
    size_t cap_gs = 0;

    double* d_A = nullptr;
    double* d_diagA = nullptr;
    double* d_V = nullptr;
    double* d_AV = nullptr;
    double* d_X = nullptr;
    double* d_AX = nullptr;
    double* d_R = nullptr;  // raw residuals for fallback when all T_r drop
    double* d_T = nullptr;
    double* d_H = nullptr;
    double* d_Q = nullptr;
    double* d_norm_sq = nullptr;
    double* d_gs_work = nullptr;

    void ensure(int n, int max_subspace, int nroots) {
        size_t req_A = static_cast<size_t>(n) * n;
        size_t req_diag = static_cast<size_t>(n);
        size_t req_sub = static_cast<size_t>(max_subspace) * n;
        size_t req_roots = static_cast<size_t>(nroots) * n;
        size_t req_H = static_cast<size_t>(max_subspace) * max_subspace;
        size_t req_Q = static_cast<size_t>(max_subspace) * nroots;
        size_t req_gs = static_cast<size_t>(max_subspace + 2);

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
        if (req_gs > cap_gs) {
            cudaFree(d_gs_work);
            CUDA_CHECK(cudaMalloc(&d_gs_work, req_gs * sizeof(double)));
            cap_gs = req_gs;
        }
    }

    ~GpuWorkspace() {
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
        cudaFree(d_gs_work);
    }
};

GpuWorkspace& get_workspace() {
    static GpuWorkspace ws;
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

__global__ void matvec_block_kernel(const double* __restrict__ A,
                                    const double* __restrict__ V_block,
                                    double* __restrict__ W,
                                    int n, int b) {
    __shared__ double tileA[kTile][kTile];
    __shared__ double tileV[kTile][kTile];

    int row = blockIdx.y * kTile + threadIdx.y;
    int col = blockIdx.x * kTile + threadIdx.x;

    double sum = 0.0;
    int num_tiles = (n + kTile - 1) / kTile;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * kTile + threadIdx.x;
        int v_row = t * kTile + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < n && a_col < n) ? A[static_cast<size_t>(row) * n + a_col] : 0.0;
        tileV[threadIdx.y][threadIdx.x] =
            (col < b && v_row < n) ? V_block[static_cast<size_t>(col) * n + v_row] : 0.0;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            sum += tileA[threadIdx.y][k] * tileV[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < n && col < b) {
        W[static_cast<size_t>(col) * n + row] = sum;
    }
}

__global__ void project_kernel(const double* __restrict__ V,
                               const double* __restrict__ AV,
                               double* __restrict__ H,
                               int n, int m) {
    int i = blockIdx.y;
    int j = blockIdx.x;
    if (i >= m || j >= m || j < i) return;

    const double* vi = V + static_cast<size_t>(i) * n;
    const double* avj = AV + static_cast<size_t>(j) * n;

    double partial = 0.0;
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        partial += vi[k] * avj[k];
    }

    double total = block_reduce_sum(partial);
    if (threadIdx.x == 0) {
        H[i * m + j] = total;
        H[j * m + i] = total;
    }
}

__global__ void ritz_vectors_kernel(const double* __restrict__ V,
                                    const double* __restrict__ AV,
                                    const double* __restrict__ Q,
                                    double* __restrict__ X,
                                    double* __restrict__ AX,
                                    int n, int m, int nroots) {
    extern __shared__ double s_Q[];
    int q_size = m * nroots;
    for (int idx = threadIdx.x; idx < q_size; idx += blockDim.x) {
        s_Q[idx] = Q[idx];
    }
    __syncthreads();

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    for (int r = 0; r < nroots; ++r) {
        double xr = 0.0;
        double axr = 0.0;
        for (int k = 0; k < m; ++k) {
            double q_kr = s_Q[k * nroots + r];
            xr += V[static_cast<size_t>(k) * n + row] * q_kr;
            axr += AV[static_cast<size_t>(k) * n + row] * q_kr;
        }
        X[static_cast<size_t>(r) * n + row] = xr;
        AX[static_cast<size_t>(r) * n + row] = axr;
    }
}

// Batched across all nroots via blockIdx.y; saves raw residual in R and
// preconditioned correction in T, accumulating ||r||^2 per root in d_norm_sq[r].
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

__global__ void scale_kernel(double* __restrict__ x, double alpha, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] *= alpha;
    }
}

__global__ void gs_coeffs_kernel(const double* __restrict__ V,
                                 const double* __restrict__ v,
                                 double* __restrict__ coef,
                                 int n, int m) {
    int j = blockIdx.x;
    const double* a = (j < m) ? V + static_cast<size_t>(j) * n : v;

    double partial = 0.0;
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        partial += a[k] * v[k];
    }
    double total = block_reduce_sum(partial);
    if (threadIdx.x == 0) coef[j] = total;
}

__global__ void gs_update_kernel(const double* __restrict__ V,
                                 const double* __restrict__ coef,
                                 double* __restrict__ v,
                                 int n, int m) {
    __shared__ double s_coef[kBlockSize];
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    double acc = 0.0;
    for (int base = 0; base < m; base += kBlockSize) {
        int cnt = min(kBlockSize, m - base);
        if (threadIdx.x < cnt) s_coef[threadIdx.x] = coef[base + threadIdx.x];
        __syncthreads();
        if (i < n) {
            for (int jj = 0; jj < cnt; ++jj) {
                acc += s_coef[jj] * V[static_cast<size_t>(base + jj) * n + i];
            }
        }
        __syncthreads();
    }
    if (i < n) v[i] -= acc;
}

bool gpu_orthonormalize_against(const double* d_V, int m, double* d_v,
                                double* d_work, int n) {
    int grid = (n + kBlockSize - 1) / kBlockSize;

    for (int pass = 0; pass < 2; ++pass) {
        int coef_blocks = (pass == 0) ? m + 1 : m;
        if (coef_blocks > 0) {
            gs_coeffs_kernel<<<coef_blocks, kBlockSize>>>(d_V, d_v, d_work, n, m);
        }
        if (m > 0) {
            gs_update_kernel<<<grid, kBlockSize>>>(d_V, d_work, d_v, n, m);
        }
    }
    gs_coeffs_kernel<<<1, kBlockSize>>>(d_V, d_v, d_work + m + 1, n, 0);

    double norms_sq[2];
    CUDA_CHECK(cudaMemcpy(norms_sq, d_work + m, 2 * sizeof(double),
                          cudaMemcpyDeviceToHost));
    double orig_norm_sq = norms_sq[0];
    double new_norm_sq = norms_sq[1];

    if (!std::isfinite(orig_norm_sq) || orig_norm_sq <= 0.0) return false;
    if (!std::isfinite(new_norm_sq) || new_norm_sq <= 0.0) return false;
    double orig_norm = std::sqrt(orig_norm_sq);
    double new_norm = std::sqrt(new_norm_sq);

    if (new_norm <= kLinDepTol * orig_norm) return false;

    scale_kernel<<<grid, kBlockSize>>>(d_v, 1.0 / new_norm, n);
    return true;
}

}  // namespace

DavidsonResult DavidsonCUDA(const Matrix& A, const Matrix& guess, int nroots,
                            double tol, int max_iter) {
    DavidsonResult res;
    const int n = A.rows();
    const int k_init = guess.cols();
    const int max_subspace = std::min(n, k_init + max_iter * nroots);

    GpuWorkspace& ws = get_workspace();
    ws.ensure(n, max_subspace, nroots);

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
    double* d_gs_work = ws.d_gs_work;

    // Copy contiguous A directly without flattening, and upload diagonal
    std::vector<double> h_diagA(n);
    for (int i = 0; i < n; ++i) h_diagA[i] = A[i][i];

    if (n > 0) {
        CUDA_CHECK(cudaMemcpy(d_A, &A[0][0], static_cast<size_t>(n) * n * sizeof(double),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_diagA, h_diagA.data(), n * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    // Batch-upload initial guesses column-major into d_V, then orthonormalize in place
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
        if (gpu_orthonormalize_against(d_V, m, d_dest, d_gs_work, n)) {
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

        // 1. Blocked matrix-vector products on newly added basis vectors
        int new_vecs = m - computed_av;
        if (new_vecs > 0) {
            t0 = Clock::now();
            dim3 block(kTile, kTile);
            dim3 grid((new_vecs + kTile - 1) / kTile, (n + kTile - 1) / kTile);
            matvec_block_kernel<<<grid, block>>>(
                d_A,
                d_V + static_cast<size_t>(computed_av) * n,
                d_AV + static_cast<size_t>(computed_av) * n,
                n, new_vecs);
            computed_av = m;
            // Wait for the matvec to finish so the timer measures its run time,
            // not just the asynchronous launch.
            CUDA_CHECK(cudaDeviceSynchronize());
            res.profile.matvec += elapsed_sec(t0);
        }

        // 2. Rayleigh-Ritz projection H = V^T (AV) (queues asynchronously in stream 0)
        t0 = Clock::now();
        {
            dim3 grid(m, m);
            project_kernel<<<grid, kBlockSize>>>(d_V, d_AV, d_H, n, m);
        }
        h_H_buf.resize(static_cast<size_t>(m) * m);
        // Implicitly synchronizes stream 0 before reading H on host
        CUDA_CHECK(cudaMemcpy(h_H_buf.data(), d_H, h_H_buf.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
        res.profile.project += elapsed_sec(t0);

        // 3. Host Jacobi diagonalization on small m x m matrix
        t0 = Clock::now();
        Matrix H_mat(m, m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                H_mat[i][j] = h_H_buf[i * m + j];

        Matrix Q_mat(m, m);
        MatrixJacobi(H_mat, 100 * m * m, &Q_mat);

        std::vector<int> order(m);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return H_mat[a][a] < H_mat[b][b]; });

        h_Q_buf.resize(static_cast<size_t>(m) * nroots);
        for (int r = 0; r < nroots; ++r) {
            int col = order[r];
            res.eigenvalues[r] = H_mat[col][col];
            for (int k = 0; k < m; ++k) {
                h_Q_buf[k * nroots + r] = Q_mat[k][col];
            }
        }
        // Reuse d_norm_sq temporarily to pass eigenvalues to the GPU
        CUDA_CHECK(cudaMemcpy(d_norm_sq, res.eigenvalues.data(), nroots * sizeof(double),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Q, h_Q_buf.data(), h_Q_buf.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
        res.profile.eigensolve += elapsed_sec(t0);

        // 4. Ritz vectors + batched residual & preconditioning across all roots
        t0 = Clock::now();
        int grid1d = (n + kBlockSize - 1) / kBlockSize;
        size_t smem_bytes = static_cast<size_t>(m) * nroots * sizeof(double);
        ritz_vectors_kernel<<<grid1d, kBlockSize, smem_bytes>>>(
            d_V, d_AV, d_Q, d_X, d_AX, n, m, nroots);

        // Copy lambdas into d_gs_work[0..nroots-1], zero d_norm_sq[0..nroots-1]
        CUDA_CHECK(cudaMemcpy(d_gs_work, d_norm_sq, nroots * sizeof(double),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(d_norm_sq, 0, nroots * sizeof(double)));

        dim3 res_grid(grid1d, nroots);
        fused_residual_precond_kernel<<<res_grid, kBlockSize>>>(
            d_X, d_AX, d_diagA, d_R, d_T, d_norm_sq, d_gs_work, n);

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

        // 5. Subspace expansion with raw-residual fallback (matches davidson.cpp)
        t0 = Clock::now();
        int added = 0;
        for (int r = 0; r < nroots && m < max_subspace; ++r) {
            if (res.residual_norms[r] < tol) continue;

            double* d_dest = d_V + static_cast<size_t>(m) * n;
            CUDA_CHECK(cudaMemcpy(d_dest, d_T + static_cast<size_t>(r) * n,
                                  n * sizeof(double), cudaMemcpyDeviceToDevice));

            if (gpu_orthonormalize_against(d_V, m, d_dest, d_gs_work, n)) {
                ++m;
                ++added;
            } else {
                ++res.dropped_corrections;
            }
        }

        // Fallback: if all preconditioned corrections were dropped, try raw residuals
        if (added == 0) {
            for (int r = 0; r < nroots && m < max_subspace; ++r) {
                if (res.residual_norms[r] < tol) continue;

                double* d_dest = d_V + static_cast<size_t>(m) * n;
                CUDA_CHECK(cudaMemcpy(d_dest, d_R + static_cast<size_t>(r) * n,
                                      n * sizeof(double), cudaMemcpyDeviceToDevice));

                if (gpu_orthonormalize_against(d_V, m, d_dest, d_gs_work, n)) {
                    ++m;
                    ++added;
                }
            }
        }
        res.profile.orthogonalize += elapsed_sec(t0);

        if (added == 0) break;
        ++res.expansions;
    }

    // Copy converged eigenvectors back to host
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