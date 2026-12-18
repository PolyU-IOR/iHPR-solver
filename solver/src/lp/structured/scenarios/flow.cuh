#pragma once
#include "model.cuh"

namespace ihpr_scenarios {
// A path buys supply, shipping capacity, a transshipment facility and
// delivery capacity. Negative sink costs are saved shortage penalties.
// The minimum scenario demand is a safe common delivery capacity.
struct Arc {
    int u, v, from, to;
    double cost, bound, flow;
};

struct Network {
    Arc *list;
    int *head;
    double *price, *shift;

    __device__ int add(int u, int v, double cost, double bound, int &m) {
        if (u < 0 || v < 0 || u >= limit || v >= limit || !isfinite(cost) || !isfinite(bound) || bound < 0.)
            return no;
        int j = m++;
        list[j] = {u, v, head[u], head[v], cost, bound, 0.};
        head[u] = head[v] = j;
        return j;
    }
};

__global__ void assemble(Index d, Network net) {
    if (threadIdx.x || blockIdx.x) return;
    int n = 2, m = 0;
    auto G = d.unit;
    for (int i = 0; i < limit; ++i)
        net.head[i] = no;
    for (int k = 0; k < d.width; ++k) {
        auto &g = G[k];
        g.i = g.j = g.market = g.edge = g.terminal = no;
        if (g.kind == Plant) {
            g.i = 0;
            g.j = n++;
        }
        if (g.kind == Relay) {
            g.i = n++;
            g.j = n++;
        }
        if (d.slot[k].demand >= 0) g.market = n++;
    }
    if (n < 5 || n > limit) {
        d.fail(35);
        return;
    }
    for (int k = 0; k < d.width; ++k) {
        auto &g = G[k];
        bool facility = g.kind == Plant || g.kind == Relay;
        if (!facility) {
            auto &src = G[g.origin], &dst = G[g.destination];
            if (g.kind == In) {
                if (src.kind != Plant || dst.kind != Relay) {
                    d.fail(36);
                    return;
                }
                g.i = src.j;
                g.j = dst.i;
            } else {
                if (src.kind != Relay || dst.market < 0) {
                    d.fail(37);
                    return;
                }
                g.i = src.j;
                g.j = dst.market;
            }
        }
        g.edge = net.add(g.i, g.j, g.cost, facility ? d.slot[k].amount : 1.e24, m);
        if (g.edge < 0) {
            d.fail(38);
            return;
        }
        if (g.market >= 0) {
            g.terminal = net.add(g.market, 1, -g.penalty, g.minimum, m);
            if (g.terminal < 0) {
                d.fail(39);
                return;
            }
        }
    }
    d.h->vertices = n;
    d.h->arcs = m;
}

// Label correction in the forward and reverse residual arcs. Strict
// improvements and a bounded parent walk protect against roundoff cycles.
__device__ bool labels(Network net, int n, bool dual, double *p, int *parent) {
    int i = threadIdx.x;
    if (i < n) {
        p[i] = (dual || i == 0) ? 0. : 1.e90;
        parent[i] = no;
    }
    __syncthreads();
    for (int r = 0; r <= n; ++r) {
        double v = 0.;
        int via = no;
        if (i < n) {
            v = p[i];
            if (dual && i <= 1) v = fmin(v, p[1 - i]);
            for (int j = net.head[i]; j >= 0;) {
                auto a = net.list[j];
                bool forward = a.v == i;
                if (forward ? a.flow < a.bound : a.flow > 0.) {
                    double t = forward ? p[a.u] + a.cost : p[a.v] - a.cost;
                    if (t < v) {
                        v = t;
                        via = j;
                    }
                }
                j = forward ? a.to : a.from;
            }
        }
        bool change = i < n && v < p[i] - 1.e-10;
        if (!__syncthreads_or(change)) return true;
        if (change) {
            p[i] = v;
            parent[i] = via;
        }
        __syncthreads();
    }
    return false;
}

__global__ void paths(Index d, Network net, int n, int budget) {
    __shared__ double p[nt];
    __shared__ int parent[nt], stop;
    for (int k = 0; k <= budget; k++) {
        if (!labels(net, n, false, p, parent)) {
            if (!threadIdx.x) d.fail(40);
            return;
        }
        if (!threadIdx.x) {
            stop = 0;
            if (p[1] >= -1.e-10) {
                d.h->augment = k;
                stop = 1;
            } else {
                double q = 1.e90;
                int j = 1;
                for (int r = 0; r < n && j > 0; r++) {
                    int e = parent[j];
                    if (e < 0) break;
                    auto a = net.list[e];
                    bool forward = a.v == j;
                    q = fmin(q, forward ? a.bound - a.flow : a.flow);
                    j = forward ? a.u : a.v;
                }
                if (j != 0 || !(q > 0. && q < 1.e23) || k == budget) {
                    d.fail(41);
                    stop = 2;
                } else {
                    for (j = 1; j != 0;) {
                        auto &a = net.list[parent[j]];
                        bool forward = a.v == j;
                        if (forward)
                            a.flow = q >= a.bound - a.flow ? a.bound : a.flow + q;
                        else
                            a.flow = q >= a.flow ? 0. : a.flow - q;
                        j = forward ? a.u : a.v;
                    }
                }
            }
        }
        __syncthreads();
        if (stop) break;
    }
    if (stop == 2) return;
    // Both directions of a zero-cost return arc fix the price gauge.
    if (!labels(net, n, true, p, parent)) {
        if (!threadIdx.x) d.fail(42);
        return;
    }
    if (threadIdx.x < n) net.price[threadIdx.x] = p[threadIdx.x] - p[0];
    if (!threadIdx.x && fabs(p[0] - p[1]) > 1.e-8) d.fail(43);
}

struct Graph {
    Buffer<Arc> arcs;
    Buffer<int> head;
    Buffer<double> dual, move;
    Network net{};

    bool solve(Structure &s) {
        auto d = s.d;
        arcs.allocate(2 * d.width);
        head.allocate(limit);
        dual.allocate(limit);
        move.allocate(d.periods);
        net = {arcs.p, head.p, dual.p, move.p};
        assemble<<<1, 1>>>(d, net);
        if (!s.ok()) return false;
        paths<<<1, nt>>>(d, net, s.h.vertices, std::min(4096, 4 * s.h.arcs));
        return s.ok();
    }
};
} // namespace ihpr_scenarios
