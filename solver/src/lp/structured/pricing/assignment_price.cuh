#pragma once
#include "../common/point.cuh"
#include <cub/device/device_radix_sort.cuh>

// Sufficient presolve certificate for scenario costs over capacitated
// fractional assignments. Recognition and construction use the raw GPU CSR.
// A price conjecture is never sufficient to accept a point.
namespace ihpr_assignment {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::checked;
using ihpr_device::nt;

enum Row : int { side = 0, scenario = 1, item = 2, bin = 3, load = 4 };

struct State {
    int failed = 0, t = -1, scenarios = 0, widest = 0, paid = 0, items = 0, bins = 0, loads = 0, hot = 0;
    double volume = 0., theta = 0., fraction = 0.;
};

struct Model {
    int n, m;
    const int *ptr, *idx;
    const double *val, *lo, *hi, *cost, *al, *au;
    int *kind, *assignment, *capacity, *lift, *list, *hot;
    double *x, *y, *z, *usage, *saving;
    State *s;

    __device__ void fail(int i) const { atomicCAS(&s->failed, 0, i); }
};

__device__ inline bool tied(double a, double b) {
    return fabs(a - b) <= 1.e-11 * (1. + fmin(fabs(a), fabs(b)));
}

__global__ void columns(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    g.assignment[j] = g.capacity[j] = g.lift[j] = -1;
    g.x[j] = g.z[j] = 0.;
    if (g.lo[j] != 0. || !(g.hi[j] > 0.) || !isfinite(g.cost[j]) || g.cost[j] < 0.) {
        g.fail(1);
        return;
    }
    if (g.cost[j] > 0. && atomicCAS(&g.s->t, -1, j) != -1) g.fail(2);
}

__global__ void rows(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    g.kind[i] = side;
    g.y[i] = g.usage[i] = 0.;
    g.hot[i] = 0;
    int b = g.ptr[i], e = g.ptr[i + 1];
    if (g.al[i] == 1. && g.au[i] == 1.) {
        if (b == e) {
            g.fail(3);
            return;
        }
        for (int q = b; q < e; ++q) {
            int j = g.idx[q];
            if (g.val[q] != 1. || g.hi[j] < 1. || j == g.s->t || atomicCAS(g.assignment + j, -1, i) != -1) {
                g.fail(4);
                return;
            }
        }
        g.kind[i] = item;
        g.list[atomicAdd(&g.s->items, 1)] = i;
    }
}

// Check for the epigraph even when it is the final entry of a long row.
__global__ void epigraph(Model g) {
    int i = blockIdx.x;
    if (g.al[i] != 0. || g.au[i] < 1.e20) return;
    int b = g.ptr[i], e = g.ptr[i + 1];
    for (int q = b + threadIdx.x; q < e; q += nt)
        if (g.idx[q] == g.s->t) {
            if (g.val[q] != 1. || atomicCAS(g.kind + i, side, scenario) != side) {
                g.fail(5);
                return;
            }
            atomicAdd(&g.s->scenarios, 1);
            atomicMax(&g.s->widest, e - b);
        }
}

__global__ void incidence(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    int b = g.ptr[i], e = g.ptr[i + 1];
    if (b == e || g.kind[i] == item) return;
    if (g.kind[i] == scenario) {
        if (e - b == g.s->widest) atomicAdd(&g.s->paid, 1);
        return;
    }
    if (g.al[i] <= -1.e20 && g.au[i] > 0 && g.au[i] < 1.e20) {
        for (int q = b; q < e; ++q)
            if (g.val[q] != 1. || g.assignment[g.idx[q]] < 0) return;
        for (int q = b; q < e; ++q) {
            if (atomicCAS(g.capacity + g.idx[q], -1, i) != -1) {
                g.fail(6);
                return;
            }
        }
        g.kind[i] = bin;
        atomicAdd(&g.s->bins, 1);
    } else if (g.al[i] == 0. && g.au[i] >= 1.e20 && e - b > 1) {
        int link = -1;
        for (int q = b; q < e; ++q) {
            int j = g.idx[q];
            if (g.assignment[j] >= 0 && g.val[q] == -1.) continue;
            if (link >= 0 || g.assignment[j] >= 0 || !(g.val[q] > 0.) || j == g.s->t) return;
            link = j;
        }
        if (link < 0) return;
        if (atomicCAS(g.lift + link, -1, i) != -1) {
            g.fail(7);
            return;
        }
        g.kind[i] = load;
        atomicAdd(&g.s->loads, 1);
    }
}

__global__ void prices(Model g) {
    int i = blockIdx.x;
    if (g.kind[i] != scenario || g.ptr[i + 1] - g.ptr[i] != g.s->widest) return;
    double p = g.cost[g.s->t] / g.s->paid;
    if (threadIdx.x == 0) g.y[i] = p;
    for (int q = g.ptr[i] + threadIdx.x; q < g.ptr[i + 1]; q += nt) {
        int j = g.idx[q];
        if (j != g.s->t) atomicAdd(g.z + j, -p * g.val[q]);
    }
}

__global__ void lift_prices(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || g.kind[i] != load) return;
    int b = g.ptr[i], e = g.ptr[i + 1], link = -1;
    double price = 0.;
    for (int q = b; q < e; ++q)
        if (g.val[q] > 0.) {
            link = g.idx[q];
            price = g.z[link] / g.val[q];
        }
    if (link < 0 || !(price >= 0.) || !isfinite(price)) {
        g.fail(8);
        return;
    }
    g.y[i] = price;
    g.z[link] = 0.;
    for (int q = b; q < e; ++q)
        if (g.idx[q] != link) atomicAdd(g.z + g.idx[q], price);
}

__global__ void initial(Model g) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= g.s->items) return;
    int i = g.list[k], b = g.ptr[i], e = g.ptr[i + 1];
    double least = DBL_MAX;
    for (int q = b; q < e; ++q) {
        int j = g.idx[q];
        if (g.capacity[j] < 0 || !isfinite(g.z[j]) || fabs(g.z[j]) > 1.e20) {
            g.fail(9);
            return;
        }
        least = fmin(least, g.z[j]);
    }
    int ties = 0;
    for (int q = b; q < e; ++q)
        ties += tied(g.z[g.idx[q]], least);
    for (int q = b; q < e; ++q) {
        int j = g.idx[q];
        if (tied(g.z[j], least)) atomicAdd(g.usage + g.capacity[j], 1. / ties);
    }
}

__global__ void congestion(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || g.kind[i] != bin) return;
    if (g.usage[i] > g.au[i] + 1.e-10) {
        g.hot[i] = 1;
        atomicAdd(&g.s->hot, 1);
        atomicAdd(&g.s->volume, g.au[i]);
    }
}

__device__ inline void minima(Model g, int b, int e, double &cold, double &warm) {
    cold = warm = 1.e30;
    for (int q = b; q < e; ++q) {
        int j = g.idx[q];
        if (g.hot[g.capacity[j]])
            warm = fmin(warm, g.z[j]);
        else
            cold = fmin(cold, g.z[j]);
    }
}

__global__ void savings(Model g) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= g.s->items) return;
    int i = g.list[k];
    double cold, warm;
    minima(g, g.ptr[i], g.ptr[i + 1], cold, warm);
    g.saving[k] = cold - warm;
}

// For a common nonnegative price theta on the congested bins, maximize
// sum_i min(cold_i, warm_i + theta) - theta*volume. Use an order statistic
// for the breakpoint and a fractional share for exact or near-exact ties.
__global__ void threshold(Model g, const double *sorted) {
    double v = g.s->volume;
    int n = g.s->items;
    if (!(v > 0. && v < n)) {
        g.fail(10);
        return;
    }
    int k = int(v);
    double price = sorted[k];
    if (k > 0 && v == k && sorted[k - 1] < 1.e29 && sorted[k] > -1.e29)
        price = .5 * (sorted[k] + sorted[k - 1]);
    if (price < 0. || price > 1.e25 || !isfinite(price)) {
        g.fail(11);
        return;
    }
    int strong = 0, equal = 0;
    for (int u = 0; u < n; ++u) {
        if (tied(sorted[u], price))
            ++equal;
        else
            strong += (sorted[u] > price);
    }
    if (strong > v + 1.e-10 || strong + equal < v - 1.e-10) {
        g.fail(12);
        return;
    }
    g.s->theta = price;
    g.s->fraction = equal ? fmin(1., fmax(0., (v - strong) / equal)) : 0.;
}

__global__ void distribute(Model g) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= g.s->items) return;
    int i = g.list[k], b = g.ptr[i], e = g.ptr[i + 1];
    double cold, warm;
    minima(g, b, e, cold, warm);
    double theta = g.s->theta, delta = cold - warm;
    double a = tied(delta, theta) ? g.s->fraction : double(delta > theta);
    double alpha = fmin(cold, warm + theta);
    int count[2] = {};
    for (int q = b; q < e; ++q) {
        int j = g.idx[q], h = g.hot[g.capacity[j]];
        count[h] += tied(g.z[j], h ? warm : cold);
    }
    if ((a > 0. && !count[1]) || (a < 1. && !count[0])) {
        g.fail(13);
        return;
    }
    g.y[i] = alpha;
    for (int q = b; q < e; ++q) {
        int j = g.idx[q], h = g.hot[g.capacity[j]];
        double w = g.z[j];
        if (tied(w, h ? warm : cold)) g.x[j] = (h ? a : 1. - a) / count[h];
        g.z[j] = fmax(0., w + theta * h - alpha);
    }
}

__global__ void recover(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    if (g.hot[i]) g.y[i] = -g.s->theta;
    if (g.kind[i] != load) return;
    int link = -1;
    double scale = 0., mass = 0.;
    for (int q = g.ptr[i]; q < g.ptr[i + 1]; ++q) {
        if (g.val[q] > 0.) {
            link = g.idx[q];
            scale = g.val[q];
        } else
            mass += g.x[g.idx[q]];
    }
    if (link >= 0) g.x[link] = mass / scale;
}

__global__ void remaining(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || j == g.s->t) return;
    if (g.assignment[j] < 0 && g.lift[j] < 0 && g.z[j] == 0. && g.hi[j] > 1. && g.hi[j] < 1.e20)
        g.x[j] = .5 * g.hi[j];
    if (!isfinite(g.z[j]) || !isfinite(g.x[j]) || g.z[j] < 0. || g.x[j] < 0. || g.x[j] > g.hi[j] + 1.e-12)
        g.fail(14);
}

__global__ void objective(Model g) {
    int i = blockIdx.x;
    if (g.kind[i] != scenario) return;
    int t = g.s->t;
    __shared__ double buf[nt];
    double sum = 0.;
    for (int q = g.ptr[i] + threadIdx.x; q < g.ptr[i + 1]; q += nt) {
        int j = g.idx[q];
        if (j != t) sum -= g.val[q] * g.x[j];
    }
    buf[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = nt / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) buf[threadIdx.x] += buf[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (!isfinite(buf[0]) || buf[0] > g.hi[t])
            g.fail(15);
        else if (buf[0] > 0.)
            atomicMax(reinterpret_cast<unsigned long long *>(g.x + t),
                      static_cast<unsigned long long>(__double_as_longlong(buf[0])));
    }
}

inline bool plausible(const LP_info_cpu *lp) {
    if (!lp || !lp->A || !lp->A->rowPtr || lp->m < 3 || lp->n < 3 || lp->m >= (1 << 29) ||
        lp->n >= (1 << 29) || lp->A->numElements >= INT32_MAX - nt)
        return false;
    return lp->A->numElements >= 2LL * lp->m && lp->n >= lp->m;
}

inline bool certify(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &summary) {
    const int m = raw.m, n = raw.n;
    if (!raw.A->rowPtr) return false;
    size_t available = 0, total = 0;
    checked(cudaMemGetInfo(&available, &total));
    if (48ULL * n + 80ULL * m + (size_t(1) << 30) > available) return false;
    State init;
    Buffer<State> state(1);
    checked(cudaMemcpy(state.p, &init, sizeof(State), cudaMemcpyHostToDevice));
    Buffer<int> kind(m), assignment(n), capacity(n), lift(n), list(m), hot(m);
    Buffer<double> x(n), y(m), z(n), usage(m), saving(m);
    Model g{n,      m,      raw.A->rowPtr, raw.A->colIndex, raw.A->value, raw.l,  raw.u,  raw.c,
            raw.AL, raw.AU, kind.p,        assignment.p,    capacity.p,   lift.p, list.p, hot.p,
            x.p,    y.p,    z.p,           usage.p,         saving.p,     state.p};
    columns<<<blocks(n), nt>>>(g);
    auto a = state.get();
    if (a.failed || a.t < 0) return false;
    rows<<<blocks(m), nt>>>(g);
    epigraph<<<m, nt>>>(g);
    incidence<<<blocks(m), nt>>>(g);
    a = state.get();
    if (a.failed || !a.items || !a.bins || !a.paid) return false;
    auto rejected = [&]() {
        checked(cudaGetLastError());
        a = state.get();
        return a.failed != 0;
    };
    int ni = blocks(a.items);
    prices<<<m, nt>>>(g);
    lift_prices<<<blocks(m), nt>>>(g);
    initial<<<ni, nt>>>(g);
    if (rejected()) return false;
    congestion<<<blocks(m), nt>>>(g);
    if (rejected()) return false;
    if (a.hot) {
        savings<<<ni, nt>>>(g);
        Buffer<double> sorted(a.items);
        size_t bytes = 0;
        checked(cub::DeviceRadixSort::SortKeysDescending(nullptr, bytes, saving.p, sorted.p, a.items));
        Buffer<unsigned char> temp(std::max(size_t{1}, bytes));
        checked(cub::DeviceRadixSort::SortKeysDescending(temp.p, bytes, saving.p, sorted.p, a.items));
        threshold<<<1, 1>>>(g, sorted.p);
        if (rejected()) return false;
    }
    distribute<<<ni, nt>>>(g);
    recover<<<blocks(m), nt>>>(g);
    remaining<<<blocks(n), nt>>>(g);
    objective<<<m, nt>>>(g);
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
} // namespace ihpr_assignment
