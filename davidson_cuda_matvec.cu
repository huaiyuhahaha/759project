#include "davidson.h"
#include "matrix.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Vec = std::vector<double>;
using Clock = std::chrono::steady_clock;

constexpr double kDenomFloor = 1e-8;
constexpr long long kJacobiRotationsPerEntry = 50;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void cuda_check(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " +
                                 cudaGetErrorString(err));
    }
}

struct DeviceBuffer {
    double* ptr = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        if (count > 0) {
            cuda_check(cudaMalloc(&ptr, count * sizeof(double)), "cudaMalloc");
        }
    }
    ~DeviceBuffer() {
        if (ptr) {
            cudaFree(ptr);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        s += a[i] * b[i];
    return s;
}

// One warp per row: coalesced reads across row-major A, warp-shuffle reduction.
__global__ void matvec_warp_kernel(const double* __restrict__ A,
                                   const double* __restrict__ v,
                                   double* __restrict__ out,
                                   int n) {
    constexpr int kWarpSize = 32;
    const int warp_in_block = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int warps_per_block = blockDim.x / kWarpSize;
    const int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= n)
        return;

    const double* row_ptr = A + static_cast<std::size_t>(row) * n;
    double sum = 0.0;
    for (int j = lane; j < n; j += kWarpSize) {
        sum += row_ptr[j] * v[j];
    }
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        out[row] = sum;
    }
}

}  // namespace

DavidsonResult DavidsonCUDAMatvecOnly(const Matrix& A, const Matrix& guess, int nroots,
                                      double tol, int max_iter) {
    const int n = A.rows();
    if (A.cols() != n)
        throw std::invalid_argument("Davidson requires a square matrix");
    if (guess.rows() != n)
        throw std::invalid_argument("Davidson guess must have one row per matrix row");
    if (nroots < 1 || nroots > n)
        throw std::invalid_argument("Davidson nroots must be in [1, n]");
    if (!(tol > 0) || max_iter < 1)
        throw std::invalid_argument("Davidson requires tol > 0 and max_iter >= 1");

    const std::size_t nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const std::size_t bytes_A = nn * sizeof(double);
    const std::size_t bytes_v = static_cast<std::size_t>(n) * sizeof(double);

    // Upload A once to device memory (counted in 'other', outside per-kernel timers).
    DeviceBuffer d_A(nn);
    DeviceBuffer d_v(static_cast<std::size_t>(n));
    DeviceBuffer d_Av(static_cast<std::size_t>(n));
    cuda_check(cudaMemcpy(d_A.ptr, A[0], bytes_A, cudaMemcpyHostToDevice),
               "cudaMemcpy A H2D");

    constexpr int kThreadsPerBlock = 256;
    constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
    const int num_blocks = (n + kWarpsPerBlock - 1) / kWarpsPerBlock;

    auto matvec_gpu = [&](const Vec& v) -> Vec {
        Vec out(n);
        cuda_check(cudaMemcpy(d_v.ptr, v.data(), bytes_v, cudaMemcpyHostToDevice),
                   "cudaMemcpy v H2D");
        matvec_warp_kernel<<<num_blocks, kThreadsPerBlock>>>(d_A.ptr, d_v.ptr, d_Av.ptr, n);
        cuda_check(cudaGetLastError(), "matvec_warp_kernel launch");
        cuda_check(cudaMemcpy(out.data(), d_Av.ptr, bytes_v, cudaMemcpyDeviceToHost),
                   "cudaMemcpy Av D2H");
        return out;
    };

    DavidsonResult result;
    DavidsonProfile& prof = result.profile;
    std::vector<Vec> V, AV;

    auto add_to_basis = [&](Vec v) {
        auto t0 = Clock::now();
        const bool independent = orthonormalize_against(V, v);
        prof.orthogonalize += seconds_since(t0);
        if (!independent)
            return false;
        t0 = Clock::now();
        AV.push_back(matvec_gpu(v));
        prof.matvec += seconds_since(t0);
        V.push_back(std::move(v));
        return true;
    };

    for (int c = 0; c < guess.cols(); ++c) {
        Vec v(n);
        for (int i = 0; i < n; ++i)
            v[i] = guess[i][c];
        add_to_basis(std::move(v));
    }
    if (static_cast<int>(V.size()) < nroots)
        throw std::invalid_argument("Davidson guess needs at least nroots independent columns");

    result.eigenvalues.assign(nroots, 0.0);
    result.residual_norms.assign(nroots, 0.0);
    result.eigenvectors = Matrix(n, nroots);
    std::vector<Vec> residuals(nroots, Vec(n));

    for (int iter = 1; iter <= max_iter; ++iter) {
        const int m = static_cast<int>(V.size());

        // Rayleigh-Ritz: H = V^T A V = Q diag(theta) Q^T.
        auto t0 = Clock::now();
        Matrix H(m, m);
        for (int i = 0; i < m; ++i)
            for (int j = i; j < m; ++j)
                H[i][j] = H[j][i] = dot(V[i], AV[j]);
        prof.project += seconds_since(t0);

        t0 = Clock::now();
        Matrix Q(0, 0);
        const long long budget = kJacobiRotationsPerEntry * m * m;
        MatrixJacobi(H, static_cast<int>(std::min<long long>(budget, INT_MAX)), &Q);

        std::vector<int> order(m);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return H[a][a] < H[b][b]; });
        prof.eigensolve += seconds_since(t0);

        // Ritz pairs x = V y, residuals r = A V y - theta x for the nroots lowest.
        t0 = Clock::now();
        bool all_converged = true;
        for (int k = 0; k < nroots; ++k) {
            const int col = order[k];
            const double theta = H[col][col];
            Vec x(n, 0.0), ax(n, 0.0);
            for (int b = 0; b < m; ++b) {
                const double y = Q[b][col];
                for (int i = 0; i < n; ++i) {
                    x[i] += y * V[b][i];
                    ax[i] += y * AV[b][i];
                }
            }
            Vec& r = residuals[k];
            for (int i = 0; i < n; ++i) {
                r[i] = ax[i] - theta * x[i];
                result.eigenvectors[i][k] = x[i];
            }
            result.eigenvalues[k] = theta;
            result.residual_norms[k] = std::sqrt(dot(r, r));
            if (!(result.residual_norms[k] < tol))
                all_converged = false;
        }
        prof.ritz += seconds_since(t0);
        result.iterations = iter;
        result.subspace_size = m;
        if (all_converged) {
            result.converged = true;
            return result;
        }
        if (iter == max_iter)
            break;

        // Expand with diagonal-preconditioned corrections for unconverged roots.
        int added = 0;
        for (int k = 0; k < nroots; ++k) {
            if (result.residual_norms[k] < tol)
                continue;
            const auto tp = Clock::now();
            Vec delta(n);
            for (int i = 0; i < n; ++i) {
                double d = result.eigenvalues[k] - A[i][i];
                if (std::abs(d) < kDenomFloor)
                    d = std::copysign(kDenomFloor, d);
                delta[i] = residuals[k][i] / d;
            }
            prof.precondition += seconds_since(tp);
            if (add_to_basis(std::move(delta)))
                ++added;
            else
                ++result.dropped_corrections;
        }
        if (added == 0) {
            for (int k = 0; k < nroots; ++k)
                if (!(result.residual_norms[k] < tol) && add_to_basis(residuals[k]))
                    ++added;
        }
        if (added == 0)
            break;
        ++result.expansions;
    }
    return result;
}