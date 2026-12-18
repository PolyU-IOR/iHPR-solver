#pragma once
// Recognize chains of nearly common decisions with two-stage flow recourse.
// A proposal only. Neither the matrix nor any original bound is modified.
#include <math_constants.h>
#include "../newton/dense_normal.cuh"
#include "../../presolve/row_sparsify_device.h"

namespace ihpr_scenarios {
using ihpr_device::Buffer;
using ihpr_device::checked;
using ihpr_device::blocks;
using ihpr_device::nt;
constexpr int limit = 240, no = -1;

struct Model {
    const int *start, *col;
    const double *a, *cost, *lo, *hi, *lower, *upper;
    int m, n;
};

struct Report {
    int bad, tiny, links, heads, vertices, arcs, augment;
    double allowance;
};

struct Column {
    int degree, prev, next, link, tag, pool, ship, mid, customer;
};

struct Row {
    int type, lack, extra;
};

struct Entry {
    int var, cap, slack, flow, balance, demand;
    double amount, loss;
};

enum Kind { Plant = 0, Relay = 1, In = 2, Out = 3 };

struct Group {
    int kind, origin, destination;
    int i, j, market, edge, terminal;
    double cost, minimum, penalty;
};

struct Index {
    Column *v;
    Row *r;
    Entry *slot;
    Group *unit;
    Report *h;
    int width, periods;

    __device__ void fail(int k) const { atomicMax(&h->bad, k); }

    __device__ void bind(int *p, int k, int error) const {
        if (atomicCAS(p, no, k) != no) fail(error);
    }

    __device__ bool short_box(Model a, int j) const {
        return a.cost[j] == 0. && a.hi[j] > 0. && a.hi[j] <= 1.e-6;
    }
};

// The inexpensive initial test precedes allocation of any working copies.
__global__ void inspect(Model a, Index d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    bool column =
        j < a.n && (a.lo[j] != 0. || !(a.hi[j] > 0.) || !(a.cost[j] >= 0.) || !isfinite(a.cost[j]));
    bool row = j < a.m && (a.lower[j] != a.upper[j] || a.lower[j] < 0. || !isfinite(a.upper[j]));
    int reason = __any_sync(0xffffffff, row) ? 2 : (__any_sync(0xffffffff, column) ? 1 : 0);
    int tiny = __popc(__ballot_sync(0xffffffff, j < a.n && d.short_box(a, j)));
    if (!(threadIdx.x & 31)) {
        if (reason) d.fail(reason);
        if (tiny) atomicAdd(&d.h->tiny, tiny);
    }
}

__global__ void begin(Model a, Index d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) d.v[i] = {0, no, no, no, no, no, no, no, no};
    if (i < a.m) d.r[i] = {no, no, no};
}

__global__ void count(Model a, Index d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m) return;
    for (int k = a.start[i]; k < a.start[i + 1]; ++k)
        atomicAdd(&d.v[a.col[k]].degree, 1);
}

__global__ void chains(Model a, Index d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m || a.lower[i] != 0. || a.start[i + 1] - a.start[i] != 3) return;
    int x = no, y = no, s = no;
    for (int k = a.start[i]; k < a.start[i + 1]; ++k) {
        int j = a.col[k];
        if (a.a[k] == -1.)
            y = j;
        else if (a.a[k] != 1.)
            return;
        else if (d.short_box(a, j) && d.v[j].degree == 1)
            s = j;
        else
            x = j;
    }
    if (s < 0) return;
    if (x < 0 || y < 0 || x == y || a.hi[x] != a.hi[y] || a.cost[y] != 0.) {
        d.fail(3);
        return;
    }
    d.bind(&d.v[x].next, y, 4);
    d.bind(&d.v[y].prev, x, 4);
    d.bind(&d.v[x].link, i, 4);
    d.r[i] = {0, s, no};
    atomicAdd(&d.h->links, 1);
}

__global__ void roots(Model a, Index d, int *label) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.n) return;
    const auto &v = d.v[j];
    label[j] = int(v.prev < 0 && v.next >= 0);
    if (label[j]) atomicAdd(&d.h->heads, 1);
}

__global__ void follow(Model a, Index d, const int *label) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.n || d.v[j].prev >= 0 || d.v[j].next < 0) return;
    int r = label[j] - 1;
    if (r < 0 || r >= d.width) {
        d.fail(5);
        return;
    }
    for (int k = r; k < d.periods * d.width; k += d.width) {
        if (j < 0) {
            d.fail(6);
            return;
        }
        d.v[j].tag = k;
        d.slot[k].var = j;
        j = d.v[j].next;
    }
    if (j >= 0) d.fail(7);
}

// A capacity row has a single investment with negative coefficient,
// nonnegative flows and a distinct free nonnegative slack.
__global__ void capacities(Model a, Index d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m || d.r[i].type == 0) return;
    int tag = no, slack = no, last = no, n = 0;
    double amount = 0.;
    for (int k = a.start[i]; k < a.start[i + 1]; ++k) {
        int j = a.col[k];
        if (d.v[j].tag < 0) continue;
        if (tag >= 0 || !(a.a[k] < 0.) || !isfinite(a.a[k])) {
            d.fail(8);
            return;
        }
        tag = d.v[j].tag;
        amount = -a.a[k];
    }
    if (tag < 0) return;
    for (int k = a.start[i]; k < a.start[i + 1]; ++k) {
        int j = a.col[k];
        if (d.v[j].tag == tag) continue;
        if (a.a[k] != 1.) {
            d.fail(9);
            return;
        }
        if (d.v[j].degree == 1) {
            if (slack >= 0 || a.cost[j] != 0.) {
                d.fail(10);
                return;
            }
            slack = j;
        } else {
            last = j;
            ++n;
        }
    }
    if (!n || slack < 0 || a.lower[i] != 0. || (n == 1 && amount != 1.)) {
        d.fail(11);
        return;
    }
    auto &w = d.slot[tag];
    if (atomicCAS(&w.cap, no, i) != no) {
        d.fail(12);
        return;
    }
    w.slack = slack;
    w.amount = amount;
    if (n == 1) {
        d.bind(&d.v[last].ship, tag, 13);
        w.flow = last;
    } else {
        if (a.hi[w.var] != 1.) {
            d.fail(14);
            return;
        }
        for (int k = a.start[i]; k < a.start[i + 1]; ++k) {
            int j = a.col[k];
            if (j != slack && d.v[j].tag < 0) d.bind(&d.v[j].pool, tag, 15);
        }
    }
    d.r[i] = {1, no, no};
}

// A transshipment balance identifies the relay pool by its outgoing
// flows. Index a customer by the lowest incoming investment label.
__global__ void nodes(Model a, Index d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.m || d.r[i].type >= 0) return;
    int lack = no, extra = no, relay = no, period = no, customer = d.width, arrivals = 0;
    for (int k = a.start[i]; k < a.start[i + 1]; ++k) {
        int j = a.col[k];
        double v = a.a[k];
        if (fabs(v) != 1.) {
            d.fail(16);
            return;
        }
        const auto &w = d.v[j];
        if (w.degree == 1) {
            if (v > 0. && lack < 0)
                lack = j;
            else if (v < 0. && extra < 0)
                extra = j;
            else {
                d.fail(17);
                return;
            }
            continue;
        }
        if (w.ship < 0 || w.pool < 0 || w.ship == w.pool) {
            d.fail(18);
            return;
        }
        if (period < 0) period = w.ship / d.width;
        if (period != w.ship / d.width || period != w.pool / d.width) {
            d.fail(19);
            return;
        }
        if (v < 0.) {
            if (relay >= 0 && relay != w.pool) {
                d.fail(20);
                return;
            }
            relay = w.pool;
        } else {
            customer = min(customer, w.ship % d.width);
            ++arrivals;
        }
    }
    if (!arrivals || period < 0) {
        d.fail(21);
        return;
    }
    if (lack >= 0 && extra >= 0 && relay < 0 && a.cost[extra] == 0.) {
        d.r[i] = {3, lack, extra};
        int mark = period * d.width + customer;
        d.bind(&d.slot[mark].demand, i, 22);
        for (int k = a.start[i]; k < a.start[i + 1]; ++k) {
            int j = a.col[k];
            if (d.v[j].degree > 1) d.bind(&d.v[j].customer, customer, 23);
        }
    } else if (lack < 0 && extra < 0 && relay >= 0 && a.lower[i] == 0.) {
        d.r[i] = {2, no, no};
        d.bind(&d.slot[relay].balance, i, 24);
        for (int k = a.start[i]; k < a.start[i + 1]; ++k) {
            int j = a.col[k];
            d.bind(&d.v[j].mid, (a.a[k] > 0. ? 1 : -1) * (1 + relay % d.width) + d.width, 25);
        }
    } else
        d.fail(26);
}

__global__ void collapse(Model a, Index d) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= d.width) return;
    const auto &first = d.slot[r];
    Group g{};
    g.origin = g.destination = no;
    double cost = 0.;
    g.minimum = CUDART_INF;
    g.penalty = 0.;
    for (int k = r; k < d.width * d.periods; k += d.width) {
        auto &s = d.slot[k];
        s.loss = 0.;
        if (s.var < 0 || s.cap < 0 || s.amount != first.amount || (s.flow < 0) != (first.flow < 0) ||
            (s.balance < 0) != (first.balance < 0) || (s.demand < 0) != (first.demand < 0)) {
            d.fail(27);
            return;
        }
        if (s.demand >= 0) {
            int j = d.r[s.demand].lack;
            if (j < 0) {
                d.fail(28);
                return;
            }
            if (k == r) g.penalty = a.cost[j];
            if (a.cost[j] != g.penalty) {
                d.fail(29);
                return;
            }
            g.minimum = fmin(g.minimum, a.lower[s.demand]);
        }
        if (s.flow < 0) {
            if (s.demand >= 0) {
                d.fail(30);
                return;
            }
            g.kind = s.balance < 0 ? Plant : Relay;
        } else {
            auto &v = d.v[s.flow];
            if (v.mid < 0 || v.pool < 0 || s.balance >= 0 || v.mid == d.width) {
                d.fail(31);
                return;
            }
            int kind = v.mid > d.width ? In : Out;
            int origin = v.pool % d.width;
            int dest = kind == In ? v.mid - d.width - 1 : v.customer;
            if (dest < 0 || dest >= d.width || (kind == Out && origin != d.width - v.mid - 1) ||
                (kind == In && v.customer >= 0)) {
                d.fail(32);
                return;
            }
            if (k == r) {
                g.kind = kind;
                g.origin = origin;
                g.destination = dest;
            }
            if (kind != g.kind || origin != g.origin || dest != g.destination) {
                d.fail(33);
                return;
            }
            cost += a.cost[s.flow];
        }
    }
    g.cost = (cost + a.cost[first.var] / first.amount) / d.periods;
    if (!(g.cost >= 0.) || !isfinite(g.cost)) d.fail(34);
    d.unit[r] = g;
}

struct Structure {
    Buffer<Report> flags;
    Buffer<Column> cols;
    Buffer<Row> rows;
    Buffer<Entry> copies;
    Buffer<Group> groups;
    Model a{};
    Index d{};
    Report h{};

    bool ok() {
        checked(cudaGetLastError());
        h = flags.get();
        return h.bad == 0;
    }

    bool build(const LP_info_gpu &raw) {
        auto *z = raw.A;
        int n = raw.n, m = raw.m;
        if (!z || z->rowPtr64 || z->colIndex64 || !z->rowPtr || !z->colIndex || m < 1000 || n < m ||
            n > 8000000 || z->numElements < 2LL * m || z->numElements > 6LL * n)
            return false;
        flags.allocate(1);
        flags.zero_async(1);
        d.h = flags.p;
        a = {z->rowPtr, z->colIndex, z->value, raw.c, raw.l, raw.u, raw.AL, raw.AU, m, n};
        inspect<<<blocks(n), nt>>>(a, d);
        if (!ok() || h.tiny < n / 100) return false;
        size_t avail = 0, total_bytes = 0;
        checked(cudaMemGetInfo(&avail, &total_bytes));
        if (140ULL * n + 32ULL * m + (size_t(1) << 29) > avail) return false;
        cols.allocate(n);
        rows.allocate(m);
        d.v = cols.p;
        d.r = rows.p;
        begin<<<blocks(n), nt>>>(a, d);
        count<<<blocks(m), nt>>>(a, d);
        chains<<<blocks(m), nt>>>(a, d);
        Buffer<int> scan(n);
        roots<<<blocks(n), nt>>>(a, d, scan.p);
        if (!ok() || h.links != h.tiny || h.heads < 1 || h.heads > 8192 || h.links % h.heads) return false;
        d.width = h.heads;
        d.periods = 1 + h.links / h.heads;
        if (d.periods > 8192 || d.width * d.periods > n) return false;
        size_t bytes = 0;
        checked(cub::DeviceScan::InclusiveSum(nullptr, bytes, scan.p, scan.p, n));
        Buffer<unsigned char> temp(bytes);
        checked(cub::DeviceScan::InclusiveSum(temp.p, bytes, scan.p, scan.p, n));
        int total = d.width * d.periods;
        copies.allocate(total);
        groups.allocate(d.width);
        checked(cudaMemsetAsync(copies.p, 255, sizeof(Entry) * total));
        d.slot = copies.p;
        d.unit = groups.p;
        follow<<<blocks(n), nt>>>(a, d, scan.p);
        if (!ok()) return false;
        capacities<<<blocks(m), nt>>>(a, d);
        if (!ok()) return false;
        nodes<<<blocks(m), nt>>>(a, d);
        if (!ok()) return false;
        collapse<<<blocks(d.width), nt>>>(a, d);
        return ok();
    }
};
} // namespace ihpr_scenarios
