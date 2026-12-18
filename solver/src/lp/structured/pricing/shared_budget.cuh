#pragma once
#include "../common/point.cuh"

// Sufficient primal-dual witness for resource budgets and local envelopes.
// All recognition and numerical construction are on the raw device model.
namespace ihpr_budget {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::checked;
using ihpr_device::nt;
constexpr int none = 0x7fffffff;

struct State {
    int failed = 0, t = -1, h = -1, nlevels = 0, count = 0;
    double first = DBL_MAX, spent = 0.;
};

struct Model {
    int n, m, cap;
    const int *ptr, *idx;
    const double *val, *lo, *hi, *cost, *al, *au;
    int *owner, *hit, *rows;
    double *x, *y, *z, *rate, *price;
    State *s;

    __device__ void fail(int i) const { atomicCAS(&s->failed, 0, i); }
};

__device__ inline void take_min(double *address, double x) {
    auto p = reinterpret_cast<unsigned long long *>(address);
    auto old = atomicCAS(p, 0ULL, 0ULL);
    while (x < __longlong_as_double(old)) {
        auto prev = old;
        old = atomicCAS(p, prev, static_cast<unsigned long long>(__double_as_longlong(x)));
        if (prev == old) return;
    }
}

__global__ void classify(Model s) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= s.n) return;
    s.hit[j] = none;
    s.owner[j] = -1;
    s.x[j] = s.z[j] = 0.;
    if (!(s.lo[j] < s.hi[j] && isfinite(s.cost[j]))) {
        s.fail(1);
        return;
    }
    if (s.lo[j] <= -1e20 && s.hi[j] >= 1e20 && s.cost[j] < 0) {
        atomicAdd(&s.s->nlevels, 1);
        s.x[j] = DBL_MAX;
    } else if (s.lo[j] != 0)
        s.fail(2);
    else if (s.cost[j] < 0) {
        if (atomicCAS(&s.s->t, -1, j) != -1) s.fail(3);
    } else if (s.cost[j] > 0) {
        if (atomicCAS(&s.s->h, -1, j) != -1) s.fail(4);
    }
}

__global__ void resources(Model s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m) return;
    int b = s.ptr[i], e = s.ptr[i + 1];
    if (s.al[i] != s.au[i] || !isfinite(s.al[i]) || e - b < 3) {
        s.fail(5);
        return;
    }
    if (e - b == 3) return;
    if (s.al[i] < 0) {
        s.fail(6);
        return;
    }
    int id = atomicAdd(&s.s->count, 1);
    if (id >= s.cap) {
        s.fail(7);
        return;
    }
    int master = 0, option = 0;
    double rate = 0.;
    for (int q = b; q < e; ++q) {
        int j = s.idx[q];
        double a = s.val[q];
        if (j == s.s->t && a == 1.)
            ++master;
        else if (j == s.s->h && a < 0 && isfinite(a)) {
            rate = -a;
            ++option;
        } else if (s.cost[j] != 0 || a != 1. || atomicCAS(s.owner + j, -1, id) != -1) {
            s.fail(8);
            return;
        }
    }
    if (master != 1 || option > 1) {
        s.fail(9);
        return;
    }
    s.rate[id] = rate;
    s.rows[id] = i;
    take_min(&s.s->first, s.al[i]);
}

struct Edge {
    int k, c, w;
};

// After the first pass every accepted edge has exactly the same three roles.
// The original CSR is immutable, so later passes need no auxiliary index table.
__device__ inline Edge edge(Model s, int i) {
    Edge a{-1, -1, -1};
    int b = s.ptr[i];
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        int j = s.idx[b + p];
        double v = s.val[b + p];
        if (s.cost[j] < 0 && j != s.s->t && v == 1.)
            a.k = j;
        else if (s.cost[j] == 0 && v == -1.)
            a.c = j;
        else if (s.cost[j] == 0 && v == 1.)
            a.w = j;
    }
    return a;
}

__global__ void levels(Model s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m || s.ptr[i + 1] - s.ptr[i] != 3) return;
    auto [k, c, w] = edge(s, i);
    if (k < 0 || c < 0 || w < 0 || s.owner[c] < 0 || s.owner[w] != -1 ||
        atomicCAS(s.hit + w, none, -2) != none) {
        s.fail(10);
        return;
    }
    atomicExch(s.hit + c, 0);
    if (s.al[s.rows[s.owner[c]]] == s.s->first) take_min(s.x + k, s.al[i]);
}

__global__ void allocate_levels(Model s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m || s.ptr[i + 1] - s.ptr[i] != 3) return;
    auto [k, c, w] = edge(s, i);
    double u = s.x[k], r = u - s.al[i];
    if (u == DBL_MAX || !isfinite(r)) {
        s.fail(11);
        return;
    }
    // Nonnegative finite IEEE values have the same integer ordering.
    if (r > 0)
        atomicMax(reinterpret_cast<unsigned long long *>(s.x + c),
                  static_cast<unsigned long long>(__double_as_longlong(r)));
    if (u == s.al[i] && s.al[s.rows[s.owner[c]]] == s.s->first) atomicMin(s.hit + k, i);
}

__global__ void local_flows(Model s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m || s.ptr[i + 1] - s.ptr[i] != 3) return;
    auto [k, c, w] = edge(s, i);
    double f = s.hit[k] == i ? -s.cost[k] : 0.;
    s.y[i] = -f;
    s.z[w] = f;
    if (f != 0.) atomicAdd(s.z + c, -f);
}

__global__ void price_floors(Model s) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= s.s->count) return;
    int i = s.rows[id], slack = -1;
    double used = 0., floor = 0.;
    for (int q = s.ptr[i]; q < s.ptr[i + 1]; ++q) {
        int j = s.idx[q];
        if (s.cost[j] != 0.) continue;
        if (s.hit[j] == none) {
            if (slack >= 0) {
                s.fail(12);
                return;
            }
            slack = j;
        } else {
            used += s.x[j];
            floor = fmax(floor, -s.z[j]);
        }
    }
    double room = s.al[i] - s.s->first;
    if (slack < 0 || !(used <= room) || (room != 0 && floor != 0)) {
        s.fail(13);
        return;
    }
    // A local increase in an unpriced allocation and all its dependent
    // slacks is a null vector of the local equalities. Use this freedom to
    // fill a budget whose own slack has a restrictive upper bound.
    double rest = room - used;
    if (rest > s.hi[slack]) {
        if (floor != 0.) {
            s.fail(19);
            return;
        }
        for (int q = s.ptr[i]; q < s.ptr[i + 1] && rest > s.hi[slack]; ++q) {
            int j = s.idx[q];
            if (s.cost[j] != 0. || j == slack) continue;
            double added = fmin(rest, fmax(0., s.hi[j] - s.x[j]));
            s.x[j] += added;
            rest -= added;
        }
        if (rest > s.hi[slack]) {
            s.fail(20);
            return;
        }
    }
    s.x[slack] = rest;
    s.price[id] = floor;
}

__global__ void restore_local(Model s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m || s.ptr[i + 1] - s.ptr[i] != 3) return;
    auto [k, c, w] = edge(s, i);
    // Full bound checks below include every dependent slack.
    s.x[w] = fmax(0., (s.al[i] - s.x[k]) + s.x[c]);
}

__global__ void balance(Model s) {
    // Only the compact resource list. Select by original row for exact ties.
    int chosen = -1, t = s.s->t, h = s.s->h;
    double sum = 0.;
    for (int id = 0; id < s.s->count; ++id) {
        int i = s.rows[id];
        sum += s.price[id];
        if (s.al[i] == s.s->first && (chosen < 0 || s.rate[id] < s.rate[chosen] ||
                                      (s.rate[id] == s.rate[chosen] && i < s.rows[chosen])))
            chosen = id;
    }
    if (chosen < 0 || !(sum <= -s.cost[t])) {
        s.fail(14);
        return;
    }
    s.s->spent = sum;
    s.price[chosen] += -s.cost[t] - sum;
    s.x[t] = s.s->first;
    double rent = 0.;
    for (int id = 0; id < s.s->count; ++id) {
        s.y[s.rows[id]] = -s.price[id];
        rent += s.price[id] * s.rate[id];
    }
    if (h >= 0) {
        if (!(rent <= s.cost[h])) {
            s.fail(15);
            return;
        }
        s.z[h] = s.cost[h] - rent;
    }
}

__global__ void finish(Model s) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= s.n) return;
    if (s.owner[j] >= 0)
        s.z[j] += s.price[s.owner[j]];
    else if (s.cost[j] == 0 && s.hit[j] != -2) {
        s.fail(16);
        return;
    } else if (s.cost[j] < 0 && j != s.s->t && s.hit[j] == none) {
        s.fail(17);
        return;
    }
    if (!(isfinite(s.x[j]) && isfinite(s.z[j]) && s.z[j] >= 0 && s.x[j] >= s.lo[j] && s.x[j] <= s.hi[j]))
        s.fail(18);
}

inline bool plausible(const LP_info_cpu *lp) {
    if (!lp || !lp->A || !lp->A->rowPtr || lp->m <= 0 || lp->n <= lp->m || lp->m >= (1 << 29) ||
        lp->n >= (1 << 29) || lp->A->numElements >= INT32_MAX)
        return false;
    // Each local edge uses exactly three entries, each budget at least four.
    auto excess = lp->A->numElements - 3LL * lp->m;
    return excess > 0 && excess < lp->n - lp->m;
}

inline bool certify(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &summary) {
    const int m = raw.m, n = raw.n;
    const int cap = std::min({m, int(raw.A->numElements - 3LL * m), 1 << 18});
    if (cap < 1 || !raw.A->rowPtr) return false;
    size_t available = 0, total = 0;
    checked(cudaMemGetInfo(&available, &total));
    if (48ULL * n + 16ULL * m + 32ULL * cap + (size_t(1) << 30) > available) return false;
    State init;
    Buffer<State> state(1);
    checked(cudaMemcpy(state.p, &init, sizeof(State), cudaMemcpyHostToDevice));
    Buffer<int> owner(n), hit(n), rows(cap);
    Buffer<double> x(n), y(m), z(n), rate(cap), price(cap);
    Model model{n,     m,     cap,    raw.A->rowPtr, raw.A->colIndex, raw.A->value, raw.l,
                raw.u, raw.c, raw.AL, raw.AU,        owner.p,         hit.p,        rows.p,
                x.p,   y.p,   z.p,    rate.p,        price.p,         state.p};
    classify<<<blocks(n), nt>>>(model);
    auto a = state.get();
    if (a.failed || a.t < 0 || a.nlevels <= 0) return false;
    resources<<<blocks(m), nt>>>(model);
    a = state.get();
    if (a.failed || a.count <= 0 || a.count > cap) return false;
    auto rejected = [&]() {
        checked(cudaGetLastError());
        a = state.get();
        return a.failed != 0;
    };
    levels<<<blocks(m), nt>>>(model);
    if (rejected()) return false;
    allocate_levels<<<blocks(m), nt>>>(model);
    if (rejected()) return false;
    local_flows<<<blocks(m), nt>>>(model);
    price_floors<<<blocks(a.count), nt>>>(model);
    if (rejected()) return false;
    balance<<<1, 1>>>(model);
    if (rejected()) return false;
    restore_local<<<blocks(m), nt>>>(model);
    finish<<<blocks(n), nt>>>(model);
    if (rejected()) return false;

    // The same original-model device validator as terminal GPU presolve.
    // This path additionally requires cone and complementarity checks and
    // reserves a safety margin for accumulation on the independent replay.
    const auto validation = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    summary = validation.summary;
    const bool valid = validation.summary.lifted.passes(tol);
    if (!valid) return false;
    ihpr_cert::publish(r, summary, x.p, y.p, z.p, n, m);
    return true;
}
} // namespace ihpr_budget
