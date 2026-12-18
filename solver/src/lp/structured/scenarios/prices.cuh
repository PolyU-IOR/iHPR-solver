#pragma once
#include "flow.cuh"

namespace ihpr_scenarios {
// Across scenarios each facility purchase is paid once. A zero-sum shift
// of all plant and first relay prices preserves their aggregate rents.
__global__ void budget(Index d, Network net) {
    if (threadIdx.x || blockIdx.x) return;
    double t = CUDART_INF;
    for (int r = 0; r < d.width; r++) {
        auto g = d.unit[r];
        if (g.kind == Plant) t = fmin(t, net.price[g.j]);
        if (g.market >= 0 && g.penalty - net.price[g.market] > 1.e-10) t = fmin(t, g.penalty);
    }
    if (!isfinite(t) || t <= 1.e-10) {
        d.fail(44);
        return;
    }
    d.h->allowance = .93 * t;
}

__global__ void distribute(Model a, Index d, Network net) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= d.width || d.unit[r].market < 0) return;
    auto g = d.unit[r];
    // Moving a unit of the price deficit onto a low-demand period
    // sacrifices only demand above its minimum in the common network.
    double remaining = (g.penalty - net.price[g.market]) * d.periods;
    for (int step = 0; remaining > 1.e-9; step++) {
        if (step >= min(d.periods, 256)) {
            d.fail(45);
            return;
        }
        int best = no;
        double value = CUDART_INF;
        for (int k = r; k < d.width * d.periods; k += d.width) {
            const auto &s = d.slot[k];
            double demand = a.lower[s.demand];
            if (s.loss == 0. && demand < value) {
                value = demand;
                best = k;
            }
        }
        if (best < 0) {
            d.fail(46);
            return;
        }
        double pay = fmin(remaining, d.h->allowance);
        d.slot[best].loss = pay;
        remaining -= pay;
    }
}

__global__ void offsets(Index d, Network net) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= d.periods) return;
    double t = 0.;
    for (int j = 0; j < d.width; j++)
        t = fmax(t, d.slot[s * d.width + j].loss);
    net.shift[s] = t;
}

__global__ void center(Index d, Network net) {
    if (threadIdx.x || blockIdx.x) return;
    int free = 0;
    double sum = 0.;
    for (int s = 0; s < d.periods; s++) {
        if (net.shift[s] == 0.)
            ++free;
        else
            sum += net.shift[s];
    }
    if (!free) {
        d.fail(47);
        return;
    }
    for (int s = 0; s < d.periods; s++)
        if (net.shift[s] == 0.) net.shift[s] = -sum / free;
}

struct Point {
    double *x, *y, *z;
};

__global__ void expand(Model a, Index d, Network net, Point p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= d.width * d.periods) return;
    auto &s = d.slot[k];
    auto g = d.unit[k % d.width];
    auto f = net.list[g.edge];
    double shift = net.shift[k / d.width], toll = 0.;
    p.x[s.var] = f.flow / s.amount;
    if (s.demand >= 0) {
        int i = s.demand;
        auto row = d.r[i];
        if (row.lack < 0 || row.extra < 0 || g.terminal < 0) {
            d.fail(48);
            return;
        }
        p.x[row.lack] = fmax(0., a.lower[i] - net.list[g.terminal].flow);
        p.y[i] = g.penalty - s.loss;
    }
    if (g.kind == Plant)
        toll = net.price[g.j] - shift;
    else if (g.kind == Relay) {
        toll = net.price[g.j] - net.price[g.i];
        p.y[s.balance] = net.price[g.i] - shift;
    } else {
        p.x[s.flow] = f.flow;
        double charge = a.cost[s.flow];
        if (g.kind == In)
            toll = net.price[g.j] - net.price[g.i] - charge;
        else {
            auto dest = d.unit[g.destination];
            double value = dest.penalty - d.slot[(k / d.width) * d.width + g.destination].loss;
            toll = value - (net.price[g.i] - shift) - charge;
        }
    }
    if (!isfinite(toll) || !isfinite(p.x[s.var])) d.fail(49);
    p.y[s.cap] = -fmax(0., toll);
}

// For a saturated box spend the initial purchase charge as soon as
// possible. Otherwise make each later purchase stationary by the suffix
// sum of rents. Nonnegative link prices incur the actual slack cost.
__global__ void prices(Model a, Index d, Point p) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= d.width) return;
    auto &first = d.slot[r];
    const int end = d.width * d.periods;
    double q = 0.;
    if (p.x[first.var] == a.hi[first.var]) {
        for (int k = r; k < end - d.width; k += d.width) {
            auto &e = d.slot[k];
            q = fmax(0., q + a.cost[e.var] + e.amount * p.y[e.cap]);
            int link = d.v[e.var].link;
            if (link < 0) {
                d.fail(50);
                return;
            }
            p.y[link] = q;
        }
    } else {
        for (int k = end - d.width + r; k >= d.width; k -= d.width) {
            auto &e = d.slot[k];
            q -= e.amount * p.y[e.cap];
            int link = d.v[d.slot[k - d.width].var].link;
            if (link < 0) {
                d.fail(51);
                return;
            }
            p.y[link] = q;
        }
    }
    if (!isfinite(q)) d.fail(52);
}

__global__ void residual(Model a, Point p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m) return;
    for (int k = a.start[i]; k < a.start[i + 1]; k++)
        atomicAdd(p.z + a.col[k], -a.a[k] * p.y[i]);
}

__global__ void normal(Model a, Point p) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.n) return;
    // Preserve both sides of the actual narrow increment boxes. A
    // negative price there belongs to the upper bound in the dual cost.
    if (a.hi[j] > 1.e-6 && p.x[j] < a.hi[j] && p.z[j] < 0.) p.z[j] = 0.;
}

struct Certificate {
    Buffer<double> x, y, z;
    Point p{};

    bool lift(Structure &s, const Graph &g) {
        auto d = s.d;
        auto a = s.a;
        auto net = g.net;
        budget<<<1, 1>>>(d, net);
        if (!s.ok()) return false;
        distribute<<<blocks(d.width), nt>>>(a, d, net);
        offsets<<<blocks(d.periods), nt>>>(d, net);
        center<<<1, 1>>>(d, net);
        if (!s.ok()) return false;
        x.allocate(a.n);
        z.allocate(a.n);
        y.allocate(a.m);
        x.zero_async(a.n);
        y.zero_async(a.m);
        checked(cudaMemcpyAsync(z.p, a.cost, sizeof(double) * a.n, cudaMemcpyDeviceToDevice));
        p = {x.p, y.p, z.p};
        expand<<<blocks(d.periods * d.width), nt>>>(a, d, net, p);
        if (!s.ok()) return false;
        prices<<<blocks(d.width), nt>>>(a, d, p);
        residual<<<blocks(a.m), nt>>>(a, p);
        normal<<<blocks(a.n), nt>>>(a, p);
        return s.ok();
    }
};
} // namespace ihpr_scenarios
