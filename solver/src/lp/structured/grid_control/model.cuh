// GPU recognition of a rectangular 5-point Laplacian, affine boundary
// links, free boundary controls, and a common minimax epigraph. A rejection
// leaves the input unchanged. Only the linear workspace is used by HPR.
#pragma once
#include "../common/device.cuh"
#include <cusolverDn.h>
#include <cub/device/device_scan.cuh>
#include <stdexcept>

namespace ihpr_grid {
using ihpr_device::Buffer;
using ihpr_device::nt;
using ihpr_device::blocks;
using ihpr_device::checked;
using ihpr_device::Handles;
using ihpr_device::Seed;
using ihpr_device::prefix;

struct Info {
    int failed, first, count, width, height, obj, epigraph, observations;
    double scale, left, right, top, bottom;
};

struct Column {
    int center, adjacent, link, control;
    double alpha, beta, link_coeff;
};

constexpr int max_group = 6;

struct Group {
    int count, cut[max_group];
};

struct Cut {
    int col, row;
    double coeff, time_coeff, rhs, undo;
    int group = -1;
};

struct Grid {
    int n, m, base, nx, ny, N, k, nc, t;
    const int *ptr, *idx;
    const double *val, *al, *au, *lo, *hi, *cost;
    Column *v;
    int *center, *control, *offset;
    double *diag, *forcing;
    Info *meta;
    Cut *cut;
    Group *groups;
    bool multi;

    __device__ void fail(int code) const { atomicCAS(&meta->failed, 0, code); }
};

__global__ void init_columns(Grid g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.n) return;
    g.v[i] = {-1, -1, -1, -1, 0, 0, 0};
    if (g.cost[i] != 0) {
        if (g.cost[i] <= 0 || !isfinite(g.cost[i])) {
            g.fail(1);
            return;
        }
        atomicAdd(&g.meta->obj, 1);
        atomicMin(&g.meta->epigraph, i);
    }
}

__global__ void recognize(Grid g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    int b = g.ptr[i], e = g.ptr[i + 1];
    if (g.al[i] != g.au[i]) {
        if (e - b < 1 || e - b > 2) g.fail(2);
        return;
    }
    if (e - b == 2) return;
    if (e - b != 5 || !isfinite(g.al[i])) {
        g.fail(3);
        return;
    }
    int center = -1;
    for (int a = b; a < e; ++a) {
        if (g.val[a] == 4 && center < 0)
            center = g.idx[a];
        else if (g.val[a] != -1) {
            g.fail(4);
            return;
        }
    }
    if (center < 0 || atomicCAS(&g.v[center].center, -1, i) != -1) {
        g.fail(5);
        return;
    }
    g.center[i] = center;
    atomicMin(&g.meta->first, i);
    atomicAdd(&g.meta->count, 1);
}

__global__ void dimensions(Grid g) {
    Info &s = *g.meta;
    if (s.obj < 1 || s.count < 16 || s.first < 0 || s.first + s.count > g.m) {
        g.fail(6);
        return;
    }
    int w = 0, neighbors = 0;
    for (int p = g.ptr[s.first]; p < g.ptr[s.first + 1]; ++p) {
        int at = g.v[g.idx[p]].center;
        if (at > s.first) {
            ++neighbors;
            w = max(w, at - s.first);
        }
    }
    if (w < 3 || neighbors != 2 || s.count % w || s.count / w < 3 ||
        s.count + 2 * (w + s.count / w) + s.obj != g.n || w > 1024 || s.count / w > 1024) {
        g.fail(7);
        return;
    }
    s.width = w;
    s.height = s.count / w;
}

// Expected neighboring centers are checked exactly. Ghost order is arbitrary.
__global__ void adjacency(Grid g) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.N) return;
    int r = g.base + i, x = i % g.nx, y = i / g.nx, mask = 0;
    if (g.center[r] < 0 || g.cost[g.center[r]] != 0) {
        g.fail(8);
        return;
    }
    g.forcing[i] = g.al[r];
    for (int p = g.ptr[r]; p < g.ptr[r + 1]; ++p) {
        int j = g.idx[p];
        if (g.cost[j] != 0) {
            g.fail(9);
            return;
        }
        int q = g.v[j].center;
        if (q < 0) {
            if (atomicCAS(&g.v[j].adjacent, -1, i) != -1) g.fail(10);
        } else if (q == r)
            mask |= 16;
        else if (q == r - 1 && x > 0)
            mask |= 1;
        else if (q == r + 1 && x < g.nx - 1)
            mask |= 2;
        else if (q == r - g.nx && y > 0)
            mask |= 4;
        else if (q == r + g.nx && y < g.ny - 1)
            mask |= 8;
        else {
            g.fail(11);
            return;
        }
    }
    int want = 16 + (x > 0) + 2 * (x < g.nx - 1) + 4 * (y > 0) + 8 * (y < g.ny - 1);
    if (mask != want) g.fail(12);
}

__device__ inline bool lower(double x) {
    return x > -1e20;
}

__device__ inline bool upper(double x) {
    return x < 1e20;
}

__global__ void describe(Grid g) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m + g.n) return;
    g.offset[i] = 0;
    if (i >= g.m) {
        int j = i - g.m;
        if (!(g.lo[j] < g.hi[j])) {
            g.fail(13);
            return;
        }
        g.offset[i] = int(lower(g.lo[j])) + int(upper(g.hi[j]));
        if (g.multi && g.cost[j] > 0 && g.offset[i]) g.fail(30);
        return;
    }
    if (i >= g.base && i < g.base + g.N) return;
    int b = g.ptr[i], e = g.ptr[i + 1];
    if (g.al[i] == g.au[i]) {
        if (e - b != 2) {
            g.fail(14);
            return;
        }
        int a = (g.v[g.idx[b]].center < 0 ? b : b + 1);
        int p = 2 * b + 1 - a;
        int j = g.idx[a], h = g.idx[p];
        Column &v = g.v[j];
        if (g.cost[j] != 0 || v.center >= 0 || v.adjacent < 0 || g.v[h].center != g.base + v.adjacent ||
            g.val[a] == 0 || atomicCAS(&v.link, -1, i) != -1) {
            g.fail(15);
            return;
        }
        v.alpha = -g.val[p] / g.val[a];
        v.beta = g.al[i] / g.val[a];
        v.link_coeff = g.val[a];
        if (!(isfinite(v.alpha) && isfinite(v.beta))) {
            g.fail(16);
            return;
        }
        atomicAdd(&g.diag[v.adjacent], v.alpha);
        atomicAdd(&g.forcing[v.adjacent], v.beta);
        return;
    }
    if (!(g.al[i] < g.au[i])) {
        g.fail(17);
        return;
    }
    if (e - b == 2) {
        int t = g.cost[g.idx[b]] > 0 ? b : b + 1, j = 2 * b + 1 - t;
        if (g.cost[g.idx[t]] == 0 || g.cost[g.idx[j]] != 0 || g.val[j] == 0 ||
            !((g.val[t] > 0 && lower(g.al[i]) && !upper(g.au[i])) ||
              (g.val[t] < 0 && !lower(g.al[i]) && upper(g.au[i])))) {
            g.fail(18);
            return;
        }
        double scale = fabs(g.val[j] / g.val[t]);
        if (!(scale > 0 && isfinite(scale))) {
            g.fail(19);
            return;
        }
        atomicMax(reinterpret_cast<unsigned long long *>(&g.meta->scale),
                  static_cast<unsigned long long>(__double_as_longlong(scale)));
        atomicAdd(&g.meta->observations, 1);
    } else if (e - b != 1 || !(fabs(g.val[b]) > 0) || (g.multi && g.cost[g.idx[b]] != 0)) {
        g.fail(20);
        return;
    }
    g.offset[i] = int(lower(g.al[i])) + int(upper(g.au[i]));
}

__global__ void check_faces(Grid g, int *which) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double left = g.diag[g.nx], right = g.diag[2 * g.nx - 1];
    double top = g.diag[1], bottom = g.diag[g.N - g.nx + 1];
    if (i == 0) {
        g.meta->left = left;
        g.meta->right = right;
        g.meta->top = top;
        g.meta->bottom = bottom;
    }
    if (i < g.N) {
        int x = i % g.nx, y = i / g.nx;
        double d = (x == 0          ? left
                    : x == g.nx - 1 ? right
                                    : 0.) +
                   (y == 0          ? top
                    : y == g.ny - 1 ? bottom
                                    : 0.);
        if (g.diag[i] != d) g.fail(21);
    }
    if (i >= g.n) return;
    const Column &v = g.v[i];
    if (g.cost[i] == 0 && v.center < 0 && v.adjacent < 0) g.fail(22);
    which[i] = (g.cost[i] == 0 && v.center < 0 && v.link < 0);
}

__global__ void assign_controls(Grid g, const int *which) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || g.cost[j] != 0 || g.v[j].center >= 0 || g.v[j].link >= 0) return;
    g.v[j].control = which[j];
    g.control[which[j]] = j;
}

__global__ void inequalities(Grid g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m + g.n || g.offset[i + 1] == g.offset[i]) return;
    double l, u, a, z = 0;
    int j, r = -1, group = -1;
    if (i >= g.m) {
        j = i - g.m;
        l = g.lo[j];
        u = g.hi[j];
        a = 1;
    } else {
        r = i;
        int b = g.ptr[i];
        l = g.al[i];
        u = g.au[i];
        if (g.ptr[i + 1] - b == 2) {
            int t = g.cost[g.idx[b]] > 0 ? b : b + 1;
            z = g.val[t];
            if (g.multi) group = g.idx[t];
            b = 2 * b + 1 - t;
        }
        j = g.idx[b];
        a = g.val[b];
    }
    int out = g.offset[i];
    for (int side = 0; side < 2; ++side) {
        if (side == 0 ? !lower(l) : !upper(u)) continue;
        double scale = group >= 0 ? fabs(z) * g.meta->scale : j == g.t ? fabs(a) * g.meta->scale : fabs(a);
        double norm = (side == 0 ? 1. : -1.) / scale;
        Cut &c = g.cut[out++];
        c = {j,
             r,
             j == g.t ? 0 : a * norm,
             (j == g.t ? a : z) * g.meta->scale * norm,
             (side == 0 ? l : u) * norm,
             norm,
             group};
        if (group >= 0) {
            auto &s = g.groups[group];
            int slot = atomicAdd(&s.count, 1);
            if (slot >= max_group) {
                g.fail(31);
                return;
            }
            s.cut[slot] = out - 1;
        }
        if (!isfinite(c.rhs) || !isfinite(c.time_coeff)) g.fail(23);
    }
}

__global__ void check_groups(Grid g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || g.cost[j] == 0) return;
    auto &a = g.groups[j];
    double price = g.cost[j] / g.cost[g.t];
    if (a.count < 2 || a.count > max_group || !(price >= 1.e-6 && price <= 1.e6)) {
        g.fail(32);
        return;
    }
    for (int i = 1; i < a.count; ++i) {
        int p = a.cut[i], r = i;
        while (r > 0 && p < a.cut[r - 1]) {
            a.cut[r] = a.cut[r - 1];
            --r;
        }
        a.cut[r] = p;
    }
}

struct Topology {
    Buffer<Info> meta;
    Buffer<Column> cols;
    Buffer<int> centers, controls, which, offset;
    Buffer<double> diag, forcing;
    Buffer<Cut> cuts;
    Buffer<Group> groups;
    Info info{};
    Grid g{};

    bool inspect(const LP_info_gpu &lp) {
        const int n = lp.n, m = lp.m;
        meta.allocate(1);
        cols.allocate(n);
        centers.allocate(m);
        centers.fill(m, 255);
        info.first = m;
        info.epigraph = n;
        checked(cudaMemcpy(meta.p, &info, sizeof(Info), cudaMemcpyHostToDevice));
        g.n = n;
        g.m = m;
        g.ptr = lp.A->rowPtr;
        g.idx = lp.A->colIndex;
        g.val = lp.A->value;
        g.al = lp.AL;
        g.au = lp.AU;
        g.lo = lp.l;
        g.hi = lp.u;
        g.cost = lp.c;
        g.meta = meta.p;
        g.v = cols.p;
        g.center = centers.p;
        init_columns<<<blocks(n), nt>>>(g);
        info = meta.get();
        if (info.failed || info.obj < 1 || info.obj >= n || (info.obj > 1 && 2LL * info.obj > m))
            return false;
        g.multi = info.obj > 1;
        recognize<<<blocks(m), nt>>>(g);
        dimensions<<<1, 1>>>(g);
        info = meta.get();
        if (info.failed) return false;
        g.base = info.first;
        g.N = info.count;
        g.nx = info.width;
        g.ny = info.height;
        g.t = info.epigraph;
        diag.allocate(g.N);
        diag.fill(g.N);
        forcing.allocate(g.N);
        g.diag = diag.p;
        g.forcing = forcing.p;
        adjacency<<<blocks(g.N), nt>>>(g);
        if (meta.get().failed) return false;
        offset.allocate(n + m + 1);
        offset.fill(n + m + 1);
        g.offset = offset.p;
        describe<<<blocks(n + m), nt>>>(g);
        which.allocate(n + 1);
        which.fill(n + 1);
        check_faces<<<blocks(n), nt>>>(g, which.p);
        info = meta.get();
        if (info.failed || info.observations <= 0) return false;
        prefix(which.p, n + 1);
        prefix(offset.p, n + m + 1);
        checked(cudaMemcpy(&g.k, which.p + n, sizeof(int), cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(&g.nc, offset.p + n + m, sizeof(int), cudaMemcpyDeviceToHost));
        if (g.k < 1 || g.k > 1024 || g.nc < g.k + 1 || 1LL * g.nc * (g.k + 1) > 480000000 ||
            1LL * g.N * (g.k + 1) > 240000000)
            return false;
        controls.allocate(g.k);
        g.control = controls.p;
        cuts.allocate(g.nc);
        g.cut = cuts.p;
        if (g.multi) {
            groups.allocate(n);
            groups.fill(n);
            g.groups = groups.p;
        }
        assign_controls<<<blocks(n), nt>>>(g, which.p);
        inequalities<<<blocks(n + m), nt>>>(g);
        if (g.multi) check_groups<<<blocks(n), nt>>>(g);
        return !meta.get().failed;
    }
};
} // namespace ihpr_grid
