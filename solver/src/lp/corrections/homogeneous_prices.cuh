#pragma once
#include "../structured/common/point.cuh"

// Guarded reconstruction of prices on chains of implied zero bounds.
// A large multiplier can obliterate a small contribution to A^T y. Round
// the required nonnegative parent magnitude upward to a short significand,
// leaving precision for products and sums. Recheck on the entire input.
namespace ihpr_zero_price {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::checked;
using Word = unsigned long long;

struct Data {
    int m, n;
    const int *p, *j;
    const double *v, *l, *u, *al, *au, *c;
    double *x, *y, *z;
    int *level, *sign, *stage, *info;
    Word *key;
};

__global__ void initialize(Data a) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.n) return;
    a.level[j] = (a.l[j] == 0. && a.u[j] == 0.) ? 0 : -1;
    a.key[j] = ~Word(0);
}

// A zero-upper row with all not-yet-forced terms nonnegative forces
// those terms to zero. A zero-lower row follows the reverse rule.
__global__ void parents(Data a, int epoch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m || a.stage[i]) return;
    bool pos = a.au[i] == 0., neg = a.al[i] == 0.;
    if (!pos && !neg) return;
    int begin = a.p[i], end = a.p[i + 1];
    bool fresh = false;
    for (int k = begin; k < end; k++) {
        int j = a.j[k];
        double v = a.v[k];
        if (a.level[j] >= 0) continue;
        if (v == 0. || !isfinite(v)) return;
        fresh = true;
        pos &= (v > 0. ? a.l[j] : a.u[j]) == 0.;
        neg &= (v > 0. ? a.u[j] : a.l[j]) == 0.;
        if (!pos && !neg) return;
    }
    if (!fresh) return;
    a.stage[i] = epoch;
    a.sign[i] = pos ? 1 : -1;
    for (int k = begin; k < end; k++) {
        int j = a.j[k];
        if (a.level[j] < 0) {
            // Largest magnitude first, row number breaks ties.
            Word rank = Word(~__float_as_uint(float(fabs(a.v[k]))));
            atomicMin(a.key + j, (rank << 32) | Word(i));
        }
    }
}

__global__ void accept(Data a, int epoch) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.n) return;
    if (a.key[j] != ~Word(0) && a.level[j] < 0) {
        a.level[j] = epoch;
        atomicMax(a.info, epoch);
    }
}

__global__ void reset(Data a) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < a.n) {
        if (a.level[j] >= 0 && a.x[j] != 0.) atomicExch(a.info + 1, 1);
        a.z[j] = a.c[j];
    }
}

__global__ void retain(Data a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m) return;
    double y = a.y[i];
    if (!y) return;
    bool used = false;
    for (int k = a.p[i]; k < a.p[i + 1]; k++)
        if (a.level[a.j[k]] < 0) {
            used = true;
            break;
        }
    if (!used) {
        if ((y > 0. ? a.al[i] : a.au[i]) != 0.) atomicExch(a.info + 1, 1);
        a.y[i] = 0.;
        return;
    }
    for (int k = a.p[i]; k < a.p[i + 1]; k++)
        atomicAdd(a.z + a.j[k], -a.v[k] * y);
}

// Read and update in separate launches because several rows can modify
// different children of the same parent layer simultaneously.
__global__ void request(Data a, int epoch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m || a.stage[i] != epoch) return;
    double t = 0.;
    for (int k = a.p[i]; k < a.p[i + 1]; k++) {
        int j = a.j[k];
        if (a.level[j] == epoch && unsigned(a.key[j]) == unsigned(i))
            t = fmax(t, -a.z[j] / (a.v[k] * a.sign[i]));
    }
    if (t > 0.) {
        int e;
        double r = frexp(t * (1. + 2.e-14), &e);
        t = ldexp(ceil(ldexp(r, 32)), e - 32);
    }
    if (!isfinite(t)) atomicExch(a.info + 1, 1);
    a.y[i] = -a.sign[i] * t;
}

__global__ void apply(Data a, int epoch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m || a.stage[i] != epoch || !a.y[i]) return;
    for (int k = a.p[i]; k < a.p[i + 1]; k++)
        atomicAdd(a.z + a.j[k], -a.v[k] * a.y[i]);
}

__global__ void signs(Data a, const double *restore) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.n) return;
    if (!isfinite(a.z[j])) atomicExch(a.info + 1, 1);
    if (a.level[j] < 0) {
        if (restore) a.z[j] = restore[j];
        else if (!isfinite(a.z[j] > 0. ? a.l[j] : a.u[j])) a.z[j] = 0.;
        return;
    }
    if ((a.z[j] > 0. && a.l[j] != 0.) || (a.z[j] < 0. && a.u[j] != 0.)) a.z[j] = 0.;
}

bool reconstruct(const LP_info_gpu &raw, double *x, double *out_y, double *out_z,
                 hprlp::row_sparsify::Validation &prior, double tol) {
    if (!raw.A || !raw.A->rowPtr || raw.m <= 0 || raw.n <= 0 ||
        raw.m > (1 << 20) || raw.n > (1 << 20) ||
        raw.A->numElements > (1 << 24) || !prior.summary.valid ||
        prior.summary.primal_residual >= tol || prior.summary.objective_gap >= tol) return false;
    int n = raw.n, k = raw.m;
    Buffer<double> y(k), z(n);
    Buffer<int> level(n), sign(k), stage(k), info(2);
    Buffer<Word> key(n);
    Data a{k,   n,   raw.A->rowPtr, raw.A->colIndex, raw.A->value, raw.l,   raw.u,  raw.AL, raw.AU, raw.c,
           x, y.p, z.p,           level.p,         sign.p,       stage.p, info.p, key.p};
    checked(cudaMemcpy(y.p, out_y, k * sizeof(double), cudaMemcpyDeviceToDevice));
    info.fill(2);
    stage.fill(k);
    initialize<<<blocks(n), 256>>>(a);
    int depth = 0, limit = 0;
    do {
        for (int j = 0; j < 16; j++) {
            parents<<<blocks(k), 256>>>(a, ++limit);
            accept<<<blocks(n), 256>>>(a, limit);
        }
        depth = info.get();
    } while (depth == limit && limit < 384);
    if (!depth || depth == limit) return false;
    reset<<<blocks(n), 256>>>(a);
    retain<<<blocks(k), 256>>>(a);
    for (int j = depth; j > 0; j--) {
        request<<<blocks(k), 256>>>(a, j);
        apply<<<blocks(k), 256>>>(a, j);
    }
    // The same scatter also prices the remaining columns at the closest
    // legal z. A change of sign can spend real support, even on a box.
    signs<<<blocks(n), 256>>>(a,nullptr);
    int failed = 0;
    checked(cudaMemcpy(&failed, info.p + 1, sizeof(int), cudaMemcpyDeviceToHost));
    if (failed) return false;
    auto candidate = hprlp::row_sparsify::validate_device(&raw, x, y.p, z.p);
    auto admissible = [&] {
        const auto &s=candidate.summary;
        const double scale = 1.+std::max(fabs(s.primal_objective-raw.obj_constant),
                                         fabs(s.dual_objective-raw.obj_constant));
        return s.valid && candidate.cone_violation==0. && s.primal_residual<tol &&
               s.dual_residual<prior.summary.dual_residual && s.objective_gap<tol &&
               fabs(s.primal_objective-s.dual_objective)<tol*scale;
    };
    if (!admissible()) {
        ihpr_time::route("bound_reprice_rejected");
        signs<<<blocks(n),256>>>(a,out_z);
        candidate = hprlp::row_sparsify::validate_device(&raw,x,y.p,z.p);
        if (!admissible()) return false;
    } else ihpr_time::route("bound_reprice");
    const auto &v = candidate.summary;
    std::cout << "Recovery: price depth " << depth << " rd " << v.dual_residual
              << " gap " << v.objective_gap << " change " << v.dual_objective-prior.summary.dual_objective << "\n";
    // Keep an improved diagnostic even if catastrophic cancellation
    // precludes a solution. Only a genuinely converged candidate may
    // skip the ordinary fallback and the final original-model guard.
    checked(cudaMemcpy(out_y, y.p, k * sizeof(double), cudaMemcpyDeviceToDevice));
    checked(cudaMemcpy(out_z, z.p, n * sizeof(double), cudaMemcpyDeviceToDevice));
    prior = candidate;
    if (v.dual_residual >= tol) ihpr_time::route("improved_candidate_only");
    return true; // committed for an independent precision check
}
} // namespace ihpr_zero_price
