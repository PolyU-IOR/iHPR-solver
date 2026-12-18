#pragma once
#include "../common/device.cuh"
#include <chrono>

// Order-constrained linear costs on a unit box with a few knapsack rows.
// Reflected iteration suggests an equality partition. Restricted pricing
// and flow separation can *undo* any speculative equality. Only a full
// unaggregated primal/dual certificate is eligible for acceptance.
namespace ihpr_order {
using ihpr_device::Buffer;
using ihpr_device::checked;
using ihpr_device::nt;
using ihpr_device::blocks;
constexpr int degrees = 32, width = 12, sides = 64, groups = 384, constraints = 2048;
constexpr int inf = 1000000;
constexpr double eps = 1.e-10;

struct Stats {
    int bad, d, degree, load, k, arcs, count, code;
};

struct Graph {
    int n, m, d;
    const int *ptr, *idx;
    const double *val, *cost, *lo, *hi, *al, *au;
    Stats *s;
    int *list, *u, *v, *deg, *incident, *num, *resource;
    double *coef, *norm, *x, *y, *z;

    __device__ void edge(int i, int a) const {
        int q = atomicAdd(deg + i, 1);
        if (q >= degrees) {
            atomicExch(&s->bad, 1);
            return;
        }
        incident[q * n + i] = a;
    }
};

__device__ inline double sum_block(double a) {
    __shared__ double sm[nt / 32];
    int j = threadIdx.x;
    for (int h = 16; h; h /= 2)
        a += __shfl_down_sync(0xffffffffu, a, h);
    if (!(j & 31)) sm[j >> 5] = a;
    __syncthreads();
    a = j < (nt / 32) ? sm[j] : 0.;
    if (j < 32)
        for (int h = 16; h; h /= 2)
            a += __shfl_down_sync(0xffffffffu, a, h);
    return a;
}

__global__ void inspect(Graph a) {
    int e = blockIdx.x * nt + threadIdx.x;
    if (e >= a.m) return;
    int k = a.ptr[e], h = a.ptr[e + 1] - k;
    if (a.al[e] > -1.e20) {
        atomicExch(&a.s->bad, 1);
        return;
    }
    if (h == 2 && !a.au[e] && fabs(a.val[k]) == 1. && a.val[k + 1] == -a.val[k]) {
        int i = a.idx[k + (a.val[k] < 0.)], j = a.idx[k + (a.val[k] > 0.)];
        if (i == j) {
            atomicExch(&a.s->bad, 1);
            return;
        }
        a.u[e] = i;
        a.v[e] = j;
        a.edge(i, e);
        a.edge(j, ~e);
    } else if (h > 0 && a.au[e] > 0. && a.au[e] < 1.e20) {
        int r = atomicAdd(&a.s->d, 1);
        if (r >= sides) {
            atomicExch(&a.s->bad, 1);
            return;
        }
        a.u[e] = -1;
        a.list[r] = e;
    } else
        atomicExch(&a.s->bad, 1);
}

__global__ void transverse(Graph a) {
    int e = a.list[blockIdx.x];
    double b = 0.;
    for (int k = a.ptr[e] + threadIdx.x; k < a.ptr[e + 1]; k += nt) {
        int i = a.idx[k], q = atomicAdd(a.num + i, 1);
        double c = a.val[k];
        if (q >= width) {
            atomicExch(&a.s->bad, 1);
            continue;
        }
        a.resource[q * a.n + i] = e;
        a.coef[q * a.n + i] = c;
        b += c * c;
    }
    b = sum_block(b);
    if (!threadIdx.x) {
        if (!(b > 0.) || !isfinite(b))
            atomicExch(&a.s->bad, 1);
        else
            a.norm[blockIdx.x] = 1. / b;
    }
}

__global__ void prepare(Graph a) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= a.n) return;
    if (a.lo[i] != 0. || a.hi[i] != 1. || !isfinite(a.cost[i])) {
        atomicExch(&a.s->bad, 1);
        return;
    }
    atomicMax(&a.s->degree, a.deg[i]);
    atomicMax(&a.s->load, a.num[i]);
    // Fixed original order for the local flow sweep.
    for (int p = 1; p < a.deg[i]; p++) {
        int q = p, e = a.incident[p * a.n + i];
        while (q > 0 && abs(a.incident[(q - 1) * a.n + i]) > abs(e)) {
            a.incident[q * a.n + i] = a.incident[(q - 1) * a.n + i];
            q--;
        }
        a.incident[q * a.n + i] = e;
    }
}

__device__ inline double prices(Graph a, int i) {
    double w = a.cost[i];
    for (int p = 0; p < a.num[i]; p++)
        w += a.coef[p * a.n + i] * a.y[a.resource[p * a.n + i]];
    return w;
}

__device__ inline double stationarity(Graph a, int i) {
    double w = prices(a, i);
    for (int p = 0; p < a.deg[i]; p++) {
        int e = a.incident[p * a.n + i];
        w += e >= 0 ? a.y[e] : -a.y[~e];
    }
    return w;
}

struct Pilot {
    double *x0, *y0, *ref;
    double tau, se, sr;
};

__device__ inline double step(double v, double b, double t, double *seed, int k, int last) {
    if (k == 1) *seed = b;
    return k == last ? t : v + (*seed - v) / (k + 1.);
}

__global__ void primal(Graph a, Pilot b, int k, int last) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= a.n) return;
    double x = a.x[i], t = fmax(0., fmin(1., x - b.tau * stationarity(a, i)));
    b.ref[i] = 2. * t - x;
    a.x[i] = step(2. * t - x, x, t, b.x0 + i, k, last);
}

__global__ void dual(Graph a, Pilot b, int k, int last) {
    int h = blockIdx.x;
    if (h < a.d) {
        int e = a.list[h];
        double q = 0.;
        for (int j = a.ptr[e] + threadIdx.x; j < a.ptr[e + 1]; j += nt)
            q += b.ref[a.idx[j]] * a.val[j];
        q = sum_block(q);
        if (threadIdx.x == 0) {
            double y = a.y[e], t = fmax(0., y + b.sr * a.norm[h] * (q - a.au[e]));
            a.y[e] = step(2. * t - y, y, t, b.y0 + e, k, last);
        }
    } else {
        int e = (h - a.d) * nt + threadIdx.x;
        if (e >= a.m || a.u[e] < 0) return;
        double y = a.y[e], t = fmax(0., y + b.se * (b.ref[a.u[e]] - b.ref[a.v[e]]));
        a.y[e] = step(2. * t - y, y, t, b.y0 + e, k, last);
    }
}

// A union forest along nearly equal endpoints yields an initial restriction.
__global__ void identity(int n, int *root) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < n) root[i] = i;
}

__device__ inline int top(int *v, int i) {
    for (;;) {
        int j = atomicAdd(v + i, 0);
        if (j == i) return i;
        i = j;
    }
}

__global__ void link(Graph a, int *root, double tol) {
    int e = blockIdx.x * nt + threadIdx.x;
    if (e >= a.m || a.u[e] < 0) return;
    int i = a.u[e], j = a.v[e];
    if (fabs(a.x[i] - a.x[j]) >= tol) return;
    for (;;) {
        i = top(root, i);
        j = top(root, j);
        if (i == j) return;
        int b = max(i, j);
        if (atomicCAS(root + b, b, min(i, j)) == b) return;
    }
}

__global__ void flatten(int n, const int *root, int *id, int *flag) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= n) return;
    int j = i;
    while (root[j] != j)
        j = root[j];
    id[i] = j;
    flag[i] = int(j == i);
}

__global__ void relabel(int n, int *id, const int *scan) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < n) id[i] = scan[id[i]] - 1;
}

__global__ void pairs(Graph a, int k, const int *id, int *flag) {
    int e = blockIdx.x * nt + threadIdx.x;
    if (e >= a.m || a.u[e] < 0) return;
    int i = id[a.u[e]], j = id[a.v[e]];
    if (i != j) atomicExch(flag + i * k + j, 1);
}

__global__ void divide(int n, int *id, const int *height, int *flag) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < n) {
        int t = 2 * id[i] + int(height[i] == inf);
        id[i] = t;
        atomicExch(flag + t, 1);
    }
}

struct Scan {
    Buffer<int> flags, index;
    Buffer<unsigned char> temp;
    size_t bytes = 0;

    explicit Scan(int n) : flags(n), index(n) {
        checked(cub::DeviceScan::InclusiveSum(nullptr, bytes, flags.p, index.p, n));
        temp.allocate(bytes);
    }

    int run(int n) {
        auto b = bytes;
        checked(cub::DeviceScan::InclusiveSum(temp.p, b, flags.p, index.p, n));
        int k;
        checked(cudaMemcpy(&k, index.p + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
        return k;
    }
};

// Dense primal dictionary for the small restricted order polytope. We
// start at zero with all slacks basic. Slack prices lift to resource duals.
struct Dictionary {
    int m, k, *B, *N;
    double *T, *point, *price, *column;

    __device__ double &at(int i, int j) const { return T[(k + 1) * i + j]; }
};

__global__ void aggregate(Graph a, Dictionary b, const int *id, const int *flag, const int *pos) {
    int t = blockIdx.x;
    if (t < a.d) {
        int e = a.list[t];
        for (int p = a.ptr[e] + threadIdx.x; p < a.ptr[e + 1]; p += nt)
            atomicAdd(&b.at(t, id[a.idx[p]]), a.val[p] / a.au[e]);
        if (!threadIdx.x) b.at(t, b.k) = 1.;
        return;
    }
    int i = (t - a.d) * nt + threadIdx.x;
    if (i < b.m) b.B[i] = b.k + i;
    if (i < b.k) {
        b.N[i] = i;
        int j = b.m - b.k + i;
        b.at(j, i) = 1.;
        b.at(j, b.k) = 1.;
    }
    if (i < b.k * b.k && flag[i]) {
        int j = a.d + pos[i] - 1;
        b.at(j, i / b.k) = 1.;
        b.at(j, i % b.k) = -1.;
    }
    if (i < a.n) atomicAdd(&b.at(b.m, id[i]), a.cost[i]);
}

struct Choice {
    double value, pivot;
    int index;
};

__device__ inline Choice choose(Choice u, Choice v, double tol) {
    if (v.index < 0) return u;
    if (u.index < 0 || v.value < u.value - tol) return v;
    if (fabs(v.value - u.value) <= tol && (v.pivot > u.pivot || (v.pivot == u.pivot && v.index < u.index)))
        return v;
    return u;
}

__device__ inline Choice reduce(Choice c, double tol) {
    __shared__ Choice sm[nt];
    int t = threadIdx.x;
    sm[t] = c;
    __syncthreads();
    for (int j = nt / 2; j; j /= 2) {
        if (t < j) sm[t] = choose(sm[t], sm[t + j], tol);
        __syncthreads();
    }
    c = sm[0];
    __syncthreads();
    return c;
}

__global__ void simplex(Graph a, Dictionary b) {
    int t = threadIdx.x;
    __shared__ double row[groups + 1];
    for (int step = 0; step < 3000; step++) {
        Choice entering{0., 0., -1};
        for (int j = t; j < b.k; j += nt) {
            double r = b.at(b.m, j);
            if (r < -eps) entering = choose(entering, {r, 0., j}, 0.);
        }
        int e = reduce(entering, 0.).index;
        if (e < 0) {
            for (int i = t; i < b.m; i += nt)
                if (b.B[i] < b.k) b.point[b.B[i]] = fmin(1., fmax(0., b.at(i, b.k)));
            for (int j = t; j < b.k; j += nt)
                if (b.N[j] >= b.k && b.N[j] < b.k + a.d) b.price[b.N[j] - b.k] = fmax(0., b.at(b.m, j));
            if (!t) a.s->code = step;
            return;
        }
        Choice leaving{0., 0., -1};
        for (int i = t; i <= b.m; i += nt) {
            double v = b.at(i, e);
            b.column[i] = v;
            if (i < b.m && v > eps) leaving = choose(leaving, {fmax(0., b.at(i, b.k)) / v, v, i}, 1.e-12);
        }
        Choice w = reduce(leaving, 1.e-12);
        int l = w.index;
        if (l < 0) {
            if (!t) a.s->code = -1;
            return;
        }
        for (int j = t; j <= b.k; j += nt) {
            row[j] = (j == e ? 1. : b.at(l, j)) / w.pivot;
            b.at(l, j) = row[j];
        }
        if (!t) {
            int v = b.B[l];
            b.B[l] = b.N[e];
            b.N[e] = v;
        }
        __syncthreads();
        // Assign one warp to a tableau row, keeping all pivots on device.
        for (int i = t / 32; i <= b.m; i += nt / 32) {
            if (i == l) continue;
            double f = b.column[i];
            if (f == 0.) continue;
            for (int j = t % 32; j <= b.k; j += 32)
                b.at(i, j) = (j == e ? 0. : b.at(i, j)) - f * row[j];
        }
        __syncthreads();
    }
    if (!t) a.s->code = -2;
}

// Flow on tight arcs separates a face of the original order cone. A node
// starts with -c_i-(C^T pi)_i units. Positive excess moves along residual
// arcs to negative excess. Unreachable vertices supply the next cut.
struct Flow {
    int *height, *next, *busy;
    double *a, *delta;
};

__global__ void expand(Graph a, Dictionary b, const int *id) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < a.n) a.x[i] = b.point[id[i]];
    if (i < a.d) {
        int e = a.list[i];
        a.y[e] = b.price[i] / a.au[e];
    }
}

__global__ void supply(Graph a, Flow f) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < a.n) {
        f.a[i] = -prices(a, i);
        f.delta[i] = 0.;
    }
}

__global__ void source(int n, Flow f) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < n) f.height[i] = f.a[i] < -eps ? 0 : inf;
}

__device__ inline int neighbor(Graph a, int i, int j, int &e) {
    e = a.incident[j * a.n + i];
    int h = e < 0 ? a.u[~e] : a.v[e];
    return fabs(a.x[i] - a.x[h]) <= 1.e-8 ? h : -1;
}

__global__ void bfs(Graph a, Flow f, int depth) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= a.n || atomicAdd(f.height + i, 0) != depth) return;
    for (int j = 0; j < a.deg[i]; j++) {
        int e, h = neighbor(a, i, j, e);
        if (h < 0 || (e >= 0 && a.y[e] <= eps)) continue;
        if (atomicCAS(f.height + h, inf, depth + 1) == inf) {
            atomicMax(f.busy, depth + 1);
            if (f.a[h] > eps) atomicExch(f.busy + 1, 1);
        }
    }
}

__global__ void push(Graph a, Flow f) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= a.n || f.height[i] == inf || f.a[i] <= eps) return;
    double rest = f.a[i];
    for (int j = 0; j < a.deg[i]; j++) {
        int e, h = neighbor(a, i, j, e);
        if (h < 0 || f.height[i] != 1 + f.height[h]) continue;
        // With frozen heights at most one endpoint can write this edge.
        double t = e < 0 ? fmin(rest, a.y[~e]) : rest;
        if (t <= eps) continue;
        if (e < 0)
            a.y[~e] -= t;
        else
            a.y[e] += t;
        rest -= t;
        atomicAdd(f.delta + h, t);
        if (rest <= eps) break;
    }
    f.a[i] = rest;
}

__global__ void update(Graph a, Flow f) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= a.n) return;
    f.a[i] += f.delta[i];
    f.delta[i] = 0.;
    int k = f.height[i];
    if (f.a[i] > eps && k < inf) {
        k = inf;
        for (int j = 0; j < a.deg[i]; j++) {
            int e, h = neighbor(a, i, j, e);
            if (h < 0 || (e < 0 && a.y[~e] <= eps)) continue;
            k = min(k, 1 + f.height[h]);
        }
    }
    f.next[i] = k;
}

__global__ void normal(Graph a) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= a.n) return;
    double v = stationarity(a, i);
    a.z[i] = a.x[i] < 1.e-8 ? fmax(0., v) : a.x[i] > 1. - 1.e-8 ? fmin(0., v) : 0.;
}

__global__ void negate(int m, double *y) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < m) y[i] = -y[i];
}

inline int separate(Graph a, Flow f) {
    int nn = blocks(a.n);
    supply<<<nn, nt>>>(a, f);
    for (int it = 0; it < 2400; it += 48) {
        source<<<nn, nt>>>(a.n, f);
        checked(cudaMemset(f.busy, 0, 2 * sizeof(int)));
        int found[2], depth = 0;
        do {
            for (int j = 0; j < 8; j++)
                bfs<<<nn, nt>>>(a, f, depth++);
            checked(cudaMemcpy(found, f.busy, sizeof(found), cudaMemcpyDeviceToHost));
            if (depth >= 512) return -2;
        } while (found[0] == depth);
        if (!found[1]) return it;
        for (int h = 0; h < 48; h++) {
            push<<<nn, nt>>>(a, f);
            update<<<nn, nt>>>(a, f);
            std::swap(f.height, f.next);
        }
    }
    return -1;
}

// The degree and the number of resources intersecting each column bound
// the squared operator norm of the two row-normalized blocks separately.
inline bool refine(const LP_info_gpu &raw, double tol, double limit, double *x, double *y, double *z,
                   HPRLP_solution_summary &summary) {
    auto start = std::chrono::steady_clock::now();
    auto time = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    int n = raw.n, m = raw.m, nn = blocks(n), nm = blocks(m);
    if (n <= 0 || n > 1000000 || m < n || m > 16000000) return false;
    Buffer<Stats> s(1);
    s.fill(1);
    Buffer<int> list(sides), u(m), v(m), deg(n), incident(degrees * n), num(n), resource(width * n);
    Buffer<double> coef(width * n), norm(sides);
    deg.fill(n);
    num.fill(n);
    Graph a{n,
            m,
            0,
            raw.A->rowPtr,
            raw.A->colIndex,
            raw.A->value,
            raw.c,
            raw.l,
            raw.u,
            raw.AL,
            raw.AU,
            s.p,
            list.p,
            u.p,
            v.p,
            deg.p,
            incident.p,
            num.p,
            resource.p,
            coef.p,
            norm.p,
            x,
            y,
            z};
    inspect<<<nm, nt>>>(a);
    auto st = s.get();
    if (st.bad || !st.d) return false;
    a.d = st.d;
    transverse<<<a.d, nt>>>(a);
    prepare<<<nn, nt>>>(a);
    st = s.get();
    if (st.bad || !st.degree || !st.load) return false;
    Buffer<double> x0(n), y0(m), ref(n);
    checked(cudaMemset(x, 0, n * sizeof(double)));
    checked(cudaMemset(y, 0, m * sizeof(double)));
    double tau = .15;
    Pilot b{x0.p, y0.p, ref.p, tau, .25 / (tau * st.degree), .5 / (tau * st.load)};
    for (int epoch : {150, 300, 450, 600, 900}) {
        for (int pass = 0; pass < 2; pass++)
            for (int i = 1; i <= epoch; i++) {
                primal<<<nn, nt>>>(a, b, i, epoch);
                dual<<<nm + a.d, nt>>>(a, b, i, epoch);
            }
        checked(cudaDeviceSynchronize());
        if (time() > limit) return false;
    }
    Buffer<int> root(n), id(n);
    Scan scan(std::max(n, groups * groups));
    identity<<<nn, nt>>>(n, root.p);
    link<<<nm, nt>>>(a, root.p, .002);
    flatten<<<nn, nt>>>(n, root.p, id.p, scan.flags.p);
    int k = scan.run(n);
    if (k > groups || k <= 0) return false;
    relabel<<<nn, nt>>>(n, id.p, scan.index.p);
    Buffer<int> B(constraints), N(groups), height(n), next(n), busy(2);
    Buffer<double> mat((groups + 1) * (constraints + 1)), point(groups), price(sides), col(constraints + 1),
        amount(n), delta(n);
    Flow f{height.p, next.p, busy.p, amount.p, delta.p};
    for (int pass = 0; pass < 12 && time() < limit; pass++) {
        scan.flags.fill(k * k);
        pairs<<<nm, nt>>>(a, k, id.p, scan.flags.p);
        int nr = scan.run(k * k) + k + a.d;
        if (nr > constraints) return false;
        Dictionary b0{nr, k, B.p, N.p, mat.p, point.p, price.p, col.p};
        mat.fill((nr + 1) * (k + 1));
        point.fill(k);
        price.fill(a.d);
        aggregate<<<a.d + blocks(std::max({n, nr, k * k})), nt>>>(a, b0, id.p, scan.flags.p, scan.index.p);
        simplex<<<1, nt>>>(a, b0);
        st = s.get();
        if (st.code < 0) {
            return false;
        }
        checked(cudaMemset(y, 0, m * sizeof(double)));
        expand<<<nn, nt>>>(a, b0, id.p);
        int steps = separate(a, f);
        if (steps < 0) {
            return false;
        }
        normal<<<nn, nt>>>(a);
        negate<<<nm, nt>>>(m, y);
        const auto check = hprlp::row_sparsify::validate_device(&raw, x, y, z);
        const auto &q = check.summary;
        bool ok = check.summary.lifted.passes(tol);
        if (ok) {
            summary = q;
            return true;
        }
        scan.flags.fill(2 * k);
        divide<<<nn, nt>>>(n, id.p, f.height, scan.flags.p);
        int k1 = scan.run(2 * k);
        if (k1 <= k || k1 > groups) return false;
        relabel<<<nn, nt>>>(n, id.p, scan.index.p);
        k = k1;
    }
    return false;
}
} // namespace ihpr_order
