#pragma once
#include "../newton/dense_normal.cuh"
#include <algorithm>

namespace ihpr_transit {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::nt;
using ihpr_device::checked;
constexpr int bits = 2048, words = bits / 32, max_depth = 32, cap = 16384;

enum Role { Primary, Transit, Match, Side, Redundant };

struct Report {
    int bad, primary, aux, links, rows, eq, parts, marked, longest, npaths, total;
    unsigned long long starts;
};

struct Arc {
    int from, to, aux, match;
};

struct Vertex {
    int role, tag, component, skip, mark, ways;
};

struct Raw {
    sparseMatrix a;
    const double *l, *u, *c, *b, *h;
    Arc *e;
    Vertex *v;
    Report *r;
    int m, n;

    __device__ void reject(int i) const { atomicMax(&r->bad, i); }

    __device__ bool unique(int *p, int k) const { return atomicCAS(p, -1, k) == -1; }
};

__global__ void tag(Raw g) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= g.m) return;
    int b = g.a.rowPtr[i], e = g.a.rowPtr[i + 1];
    if (b < 0 || e <= b || e > g.a.numElements || e - b > 4096) {
        g.reject(1);
        return;
    }
    bool unit = true, zero = true, positive = true, negative = true;
    for (int k = b; k < e; k++) {
        int j = g.a.colIndex[k];
        if (j < 0 || j >= g.n) {
            g.reject(2);
            return;
        }
        double t = g.a.value[k];
        unit &= fabs(t) == 1.;
        zero &= g.c[j] == 0.;
        positive &= t == 1.;
        negative &= isfinite(t) && t < 0.;
    }
    int role = -1, id = -1;
    if (g.b[i] == g.h[i] && (g.h[i] == 1. || g.h[i] == 0.) && unit) {
        role = zero ? Transit : Primary;
        if (zero)
            for (int k = b; k < e; k++)
                atomicExch(&g.e[g.a.colIndex[k]].aux, 1);
    } else if (g.b[i] == -INFINITY && g.h[i] == 1. && positive) {
        role = Side;
        id = atomicAdd(&g.r->rows, 1);
    } else if (g.b[i] == -INFINITY && g.h[i] == 0. && negative)
        role = Redundant;
    if (role < 0) g.reject(3);
    g.v[i] = {role, id, -1, -1, -1, 0};
}

__global__ void incidence(Raw g) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= g.m) return;
    int b = g.a.rowPtr[i], e = g.a.rowPtr[i + 1];
    auto &v = g.v[i];
    if (v.role == Primary) {
        int obs = -1;
        for (int k = b; k < e; k++) {
            int j = g.a.colIndex[k];
            if (g.e[j].aux == 1) {
                if (obs != -1 || g.a.value[k] != -1.) {
                    g.reject(4);
                    return;
                }
                obs = j;
            }
        }
        if (obs >= 0) {
            if (g.b[i] != 0. || e - b < 2 || !g.unique(&g.e[obs].match, i)) {
                g.reject(5);
                return;
            }
            for (int k = b; k < e; k++) {
                int j = g.a.colIndex[k];
                if (j == obs) continue;
                if (g.a.value[k] != 1. || !g.unique(&g.e[j].match, obs)) {
                    g.reject(6);
                    return;
                }
            }
            v.role = Match;
            v.tag = obs;
            atomicAdd(&g.r->links, 1);
            return;
        }
    }
    if (v.role == Transit) {
        if (g.b[i] == 1.) v.component = atomicAdd(&g.r->parts, 1);
    } else if (v.role == Primary) {
        if (g.b[i] == 1.) v.tag = atomicAdd(&g.r->eq, 1);
    }
    for (int k = b; k < e; k++) {
        int j = g.a.colIndex[k];
        auto &a = g.e[j];
        if (v.role == Side || v.role == Redundant) {
            if (a.aux == 1) g.reject(7);
        } else if (!g.unique(g.a.value[k] > 0. ? &a.from : &a.to, i))
            g.reject(8);
    }
}

__global__ void gates(Raw g) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= g.n) return;
    Arc a = g.e[j];
    if (!isfinite(g.c[j]) || g.l[j] != 0. || g.u[j] != 1. || a.from == a.to) {
        g.reject(9);
        return;
    }
    if (a.aux == 1) {
        if (a.from < 0 || g.c[j] != 0. || (a.to >= 0 && g.b[a.to] != 0.)) {
            g.reject(10);
            return;
        }
        atomicAdd(&g.r->aux, 1);
        if (a.match >= 0) {
            if (a.to < 0 || g.b[a.from] != 0. || !g.unique(&g.v[a.from].mark, j) ||
                !g.unique(&g.v[a.to].mark, j)) {
                g.reject(11);
                return;
            }
        }
    } else {
        atomicAdd(&g.r->primary, 1);
        if (a.to >= 0 && g.b[a.to] != 0.) g.reject(12);
    }
}

__global__ void split(Raw g) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= g.n) return;
    Arc a = g.e[j];
    if (a.aux != 1 || a.match >= 0) return;
    if (a.to >= 0) {
        auto w = g.v[a.to];
        if (w.mark < 0 || g.e[w.mark].from != a.to) {
            g.reject(13);
            return;
        }
    }
    auto &u = g.v[a.from];
    if (u.mark >= 0 && g.e[u.mark].from == a.from && !g.unique(&u.skip, j)) g.reject(14);
}

__global__ void check_nodes(Raw g) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= g.m || g.v[i].role != Transit) return;
    Vertex v = g.v[i];
    bool outgoing = false;
    for (int k = g.a.rowPtr[i]; k < g.a.rowPtr[i + 1]; k++)
        outgoing |= g.a.value[k] > 0.;
    if (!outgoing) {
        g.reject(30);
        return;
    }
    if (v.mark < 0) {
        if (g.b[i] != 1.) g.reject(15);
        return;
    }
    if (g.e[v.mark].from == i && v.skip < 0) g.reject(16);
}

__global__ void origin(Raw g, int *source) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= g.n) return;
    Arc a = g.e[j];
    if (a.aux != 1 || a.match >= 0 || g.b[a.from] != 1.) return;
    int k = g.v[a.from].component;
    atomicExch(source + k, a.from);
    int i = a.to;
    for (int u = 0; u < bits && i >= 0; u++) {
        int old = atomicCAS(&g.v[i].component, -1, k);
        if (old != -1 && old != k) {
            g.reject(17);
            return;
        }
        i = g.e[g.v[i].skip].to;
    }
    if (i >= 0) g.reject(18);
}

struct Groups {
    int *offset, *gate, *source;
    unsigned *reach;

    __device__ unsigned *set(int id) const { return reach + id * words; }
};

template <bool Write> __global__ void gather(Raw g, Groups q, int *cursor) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= g.n) return;
    Arc a = g.e[j];
    if (a.aux != 1 || a.match < 0) return;
    int k = g.v[a.from].component;
    if (k < 0) {
        g.reject(19);
        return;
    }
    if (!Write) {
        g.v[a.to].component = k;
        int l = atomicAdd(q.offset + k, 1);
        if (l >= bits) g.reject(20);
        atomicMax(&g.r->longest, l + 1);
    } else {
        int id = q.offset[k] + atomicAdd(cursor + k, 1);
        q.gate[id] = j;
        g.v[a.from].tag = g.v[a.to].tag = id;
    }
}

__global__ void reach(Raw g, Groups q) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= g.n) return;
    Arc a = g.e[j];
    if (a.aux != 1 || a.match >= 0) return;
    Vertex v = g.v[a.from];
    if (v.mark < 0 || g.e[v.mark].to != a.from) return;
    int k = v.component, i = a.to;
    if (i >= 0 && g.v[i].component != k) {
        g.reject(21);
        return;
    }
    auto z = q.set(v.tag);
    for (int u = 0; u < bits && i >= 0; u++) {
        int p = g.v[i].tag - q.offset[k];
        if (p < 0 || p >= bits || g.v[i].component != k || g.v[i].tag == v.tag) {
            g.reject(22);
            return;
        }
        atomicOr(z + p / 32, 1u << (p % 32));
        i = g.e[g.v[i].skip].to;
    }
    if (i >= 0) g.reject(23);
}

__global__ void count(Raw g, Groups q) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= g.r->links) return;
    int total = 0;
    for (int j = 0; j < words; j++)
        total += __popc(q.set(i)[j]);
    atomicAdd(&g.r->marked, total);
}

// Suffix counts on the primary acyclic graph. A non-ground cycle or
// a vertex without a path to ground fails this reduction.
__global__ void suffix(Raw g) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= g.m || g.v[i].role != Primary || atomicAdd(&g.v[i].ways, 0)) return;
    int ways = 0;
    for (int p = g.a.rowPtr[i]; p < g.a.rowPtr[i + 1]; p++) {
        if (g.a.value[p] < 0.) continue;
        int k = g.e[g.a.colIndex[p]].to;
        int v = k < 0 ? 1 : atomicAdd(&g.v[k].ways, 0);
        if (!v) return;
        ways += v;
        if (ways > cap) {
            g.reject(24);
            return;
        }
    }
    if (!ways)
        g.reject(25);
    else
        atomicExch(&g.v[i].ways, ways);
}

__global__ void beginnings(Raw g, int *ptr) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j == g.n) ptr[j] = 0;
    if (j < g.m && g.v[j].role == Primary && !g.v[j].ways) g.reject(26);
    if (j >= g.n) return;
    auto a = g.e[j];
    int z = 0;
    if (a.aux != 1 && (a.from < 0 || g.b[a.from] == 1.)) z = a.to < 0 ? 1 : g.v[a.to].ways;
    ptr[j] = z;
    if (z) atomicAdd(&g.r->starts, (unsigned long long)z);
}

struct Path {
    int len, eq;
    int arc[max_depth];
    double cost;
};

__global__ void expand(Raw g, const int *ptr, int np, Path *out) {
    int k = blockIdx.x * nt + threadIdx.x;
    if (k >= np) return;
    int lo = 0, hi = g.n;
    while (hi > lo + 1) {
        int half = (lo + hi) / 2;
        if (ptr[half] <= k)
            lo = half;
        else
            hi = half;
    }
    if (k == 0) g.r->npaths = np;
    Path &x = out[k];
    int j = lo, v = g.e[j].from, d = k - ptr[lo];
    x.eq = v < 0 ? -1 : g.v[v].tag;
    double total = 0.;
    for (int i = 0; i < max_depth; i++) {
        x.arc[i] = j;
        total += g.c[j];
        v = g.e[j].to;
        if (v < 0) {
            if (d || !isfinite(total)) g.reject(27);
            x.cost = total;
            x.len = i + 1;
            atomicAdd(&g.r->total, i + 1);
            return;
        }
        j = -1;
        for (int p = g.a.rowPtr[v]; p < g.a.rowPtr[v + 1]; p++) {
            if (g.a.value[p] < 0.) continue;
            int id = g.a.colIndex[p], u = g.e[id].to;
            int q = u < 0 ? 1 : g.v[u].ways;
            if (q > d) {
                j = id;
                break;
            }
            d -= q;
        }
        if (j < 0) {
            g.reject(28);
            return;
        }
    }
    g.reject(29);
}

inline void scan(int *a, int n) {
    size_t bytes = 0;
    checked(cub::DeviceScan::ExclusiveSum(nullptr, bytes, a, a, n));
    Buffer<unsigned char> temp(std::max(size_t(1), bytes));
    checked(cub::DeviceScan::ExclusiveSum(temp.p, bytes, a, a, n));
}

inline int read(const int *p) {
    int v = 0;
    checked(cudaMemcpy(&v, p, sizeof(int), cudaMemcpyDeviceToHost));
    return v;
}

struct Network {
    Raw g{};
    Groups q{};
    Report h{};
    Buffer<Report> report;
    Buffer<Arc> arc;
    Buffer<Vertex> vertex;
    Buffer<int> offsets, gate, source;
    Buffer<unsigned> relation;
    Buffer<Path> paths;

    bool valid() {
        checked(cudaGetLastError());
        h = report.get();
        return !h.bad;
    }

    bool init(const LP_info_gpu &lp) {
        int m = lp.m, n = lp.n;
        if (m < 1 || m > 500000 || n < m || n > 1000000 || !lp.A || lp.A->rowPtr64 || lp.A->colIndex64 ||
            lp.A->numElements <= 0 || lp.A->numElements > 5000000 || lp.obj_constant != 0.)
            return false;
        report.allocate(1);
        report.zero_async(1);
        arc.allocate(n);
        vertex.allocate(m);
        checked(cudaMemset(arc.p, -1, n * sizeof(Arc)));
        g = {*lp.A, lp.l, lp.u, lp.c, lp.AL, lp.AU, arc.p, vertex.p, report.p, m, n};
        tag<<<blocks(m), nt>>>(g);
        if (!valid()) return false;
        incidence<<<blocks(m), nt>>>(g);
        if (!valid() || !h.links || h.links > 60000 || !h.parts || h.parts > 1024 || h.eq < 1 ||
            h.eq > 256 || h.rows > 30000)
            return false;
        gates<<<blocks(n), nt>>>(g);
        if (!valid() || h.primary < 1 || h.aux < 1) return false;
        split<<<blocks(n), nt>>>(g);
        check_nodes<<<blocks(m), nt>>>(g);
        if (!valid()) return false;
        offsets.allocate(h.parts + 1);
        offsets.zero_async(h.parts + 1);
        gate.allocate(h.links);
        source.allocate(h.parts);
        checked(cudaMemset(source.p, -1, h.parts * sizeof(int)));
        relation.allocate(h.links * words);
        relation.zero_async(h.links * words);
        q = {offsets.p, gate.p, source.p, relation.p};
        origin<<<blocks(n), nt>>>(g, source.p);
        gather<false><<<blocks(n), nt>>>(g, q, nullptr);
        if (!valid()) return false;
        scan(q.offset, h.parts + 1);
        if (read(q.offset + h.parts) != h.links) return false;
        Buffer<int> cursor(h.parts);
        cursor.zero_async(h.parts);
        gather<true><<<blocks(n), nt>>>(g, q, cursor.p);
        reach<<<blocks(n), nt>>>(g, q);
        count<<<blocks(h.links), nt>>>(g, q);
        for (int i = 0; i < max_depth; i++)
            suffix<<<blocks(m), nt>>>(g);
        Buffer<int> ptr(n + 1);
        beginnings<<<blocks(n + 1), nt>>>(g, ptr.p);
        if (!valid() || h.starts > cap) return false;
        scan(ptr.p, n + 1);
        int total = read(ptr.p + n);
        if (total <= 0 || total > cap) return false;
        paths.allocate(total);
        expand<<<blocks(total), nt>>>(g, ptr.p, total, paths.p);
        bool good = valid();
        h.npaths = total;
        return good;
    }
};
} // namespace ihpr_transit
