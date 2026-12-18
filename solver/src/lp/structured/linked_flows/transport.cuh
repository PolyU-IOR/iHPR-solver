#pragma once
#include "interior.cuh"

namespace ihpr_transit::lifting {
using namespace ihpr_transit::interior;
// A transportation problem per component. Active marks are both
// suppliers and recipients. The last supplier is the unit source and
// the last recipient is the ground exit.
constexpr int width = nt;

struct Record {
    int bad, largest, active, steps, moves;
    double excess, total;
};

struct Result {
    double *x, *y, *z;
    int *size, *index;
    double *flow;
    Record *r;

    __device__ void reject(int i) const { atomicMax(&r->bad, i); }
};

__global__ void primal(const Path *paths, Operator a, State s, Result out, double tau) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= a.n) return;
    double v = s.x[j];
    if (v < tau) {
        atomicAdd(&out.r->total, v);
        return;
    }
    auto &p = paths[j];
    for (int k = 0; k < p.len; k++)
        atomicAdd(out.x + p.arc[k], v);
}

__global__ void marks(Raw g, Groups q, Result out) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= g.r->links) return;
    int col = q.gate[j], i = g.e[col].match, group = g.v[g.e[col].from].component;
    double v = 0.;
    for (int p = g.a.rowPtr[i]; p < g.a.rowPtr[i + 1]; p++) {
        int id = g.a.colIndex[p];
        if (id != col) v += out.x[id];
    }
    out.x[col] = v;
    if (v > 0.) {
        int k = atomicAdd(out.size + group, 1);
        if (k >= width - 1) {
            out.reject(1);
            return;
        }
        out.index[group * width + k] = j;
        atomicMax(&out.r->largest, k + 1);
        atomicAdd(&out.r->active, 1);
    }
}

__device__ inline bool allowed(Groups q, int offset, const int *mark, int last, int i, int j) {
    if (i == last || j == last) return true;
    int u = mark[j] - offset;
    return (q.set(mark[i])[u / 32] >> (u % 32)) & 1;
}

// One block per small support. A queue entry i denotes a supplier and
// n+j a recipient. Reverse edges cancel earlier shipments. Each lane
// owns the two predecessor entries for its index during the search.
__global__ void augment(Groups q, Result out) {
    __shared__ double supply[width], want[width];
    __shared__ int pred[2 * width], queue[2 * width], target, count, stop;
    const int k = blockIdx.x, t = threadIdx.x, last = out.size[k], n = last + 1;
    if (last >= width) return;
    auto mark = out.index + k * width;
    auto f = out.flow + size_t(k) * width * width;
    if (t < n) {
        supply[t] = want[t] = t == last ? 1. : out.x[q.gate[mark[t]]];
    }
    if (!t) stop = 0;
    __syncthreads();
    constexpr double slack = 1.e-14;
    int steps = 0;
    for (int root = 0; root < n; root++) {
        while (supply[root] > slack) {
            if (++steps > n * 16) {
                if (!t) out.reject(2);
                return;
            }
            if (t < n) {
                pred[t] = t == root ? -2 : -1;
                pred[n + t] = -1;
            }
            if (!t) {
                queue[0] = root;
                count = 1;
                target = n;
            }
            __syncthreads();
            for (int u = 0; u < 2 * n; u++) {
                if (u >= count || target < n) break;
                int a = queue[u];
                __syncthreads();
                if (t < n) {
                    if (a < n) {
                        if (pred[n + t] < 0 && allowed(q, q.offset[k], mark, last, a, t)) {
                            pred[n + t] = a;
                            if (want[t] > slack)
                                atomicMin(&target, t);
                            else
                                queue[atomicAdd(&count, 1)] = n + t;
                        }
                    } else if (pred[t] == -1 && f[t * n + a - n] > slack) {
                        pred[t] = a - n;
                        queue[atomicAdd(&count, 1)] = t;
                    }
                }
                __syncthreads();
            }
            if (target == n) break;
            if (!t) {
                int j = target, depth = 0;
                double d = fmin(supply[root], want[j]);
                for (;;) {
                    int i = pred[n + j];
                    if (i == root) break;
                    if (i < 0 || i >= n || pred[i] < 0 || ++depth > n) {
                        stop = 1;
                        break;
                    }
                    j = pred[i];
                    d = fmin(d, f[i * n + j]);
                }
                if (!(d > slack)) stop = 1;
                if (!stop) {
                    j = target;
                    supply[root] -= d;
                    want[j] -= d;
                    for (;;) {
                        int i = pred[n + j];
                        f[i * n + j] += d;
                        if (i == root) break;
                        j = pred[i];
                        f[i * n + j] -= d;
                    }
                }
            }
            __syncthreads();
            if (stop) {
                if (!t) out.reject(3);
                return;
            }
        }
        __syncthreads();
    }
    if (!t) {
        double loss = 0.;
        for (int i = 0; i < n; i++)
            loss += supply[i];
        atomicAdd(&out.r->excess, loss);
        atomicAdd(&out.r->steps, steps);
        if (!isfinite(loss) || loss > 5.e-7) out.reject(4);
    }
}

// Find a physical exit to a chain that contains the target tail, and
// push the shipment through the chain until it reaches that tail.
__global__ void ship(Raw g, Groups q, Result out) {
    int k = blockIdx.y, z = blockIdx.x * nt + threadIdx.x;
    int last = out.size[k], n = last + 1;
    if (z >= n * n || last >= width) return;
    auto f = out.flow + size_t(k) * width * width;
    double vol = f[z];
    if (!(vol > 0.)) return;
    int i = z / n, j = z % n;
    auto mark = out.index + k * width;
    int u = i == last ? q.source[k] : g.e[q.gate[mark[i]]].to;
    int v = j == last ? -1 : g.e[q.gate[mark[j]]].from;
    if (u < 0) {
        out.reject(5);
        return;
    }
    for (int h = g.a.rowPtr[u]; h < g.a.rowPtr[u + 1]; h++) {
        if (g.a.value[h] <= 0.) continue;
        int id = g.a.colIndex[h], a = g.e[id].to;
        for (int d = 0; d < bits && a >= 0 && a != v; d++) {
            int next = g.v[a].skip;
            if (next < 0) {
                out.reject(6);
                return;
            }
            a = g.e[next].to;
        }
        if (a != v) continue;
        atomicAdd(out.x + id, vol);
        a = g.e[id].to;
        while (a != v) {
            int next = g.v[a].skip;
            atomicAdd(out.x + next, vol);
            a = g.e[next].to;
        }
        atomicAdd(&out.r->moves, 1);
        return;
    }
    out.reject(7);
}
} // namespace ihpr_transit::lifting
