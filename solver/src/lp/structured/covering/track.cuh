#pragma once

// Positive unit covers. Use the cold exponential predictor only to start
// a first-order phase. Each screening epoch prices the ENTIRE LP again.
struct Activity {
    double sx, sy;
    int bad;
};

struct Trace {
    Reduced r;
    int *row, *col, *next;
    double *x, *start, *y, *anchor, *reflect, *tx, *ty, *mass;
    Activity *motion;
};

__device__ inline double warp_sum(double d) {
    for (int j = 16; j; j >>= 1)
        d += __shfl_down_sync(0xffffffff, d, j);
    return d;
}

__global__ void link_counts(Trace p, double bias) {
    int k = blockIdx.x * nt + threadIdx.x;
    auto r = p.r;
    if (k >= r.n) return;
    int j = r.which[k];
    double d = p.mass[k] = pow(r.e.x[j] + bias, .45);
    p.tx[k] = .997 * d / r.e.w[j];
    p.x[k] = r.e.x[j];
    for (int h = r.a.ptr[j]; h < r.a.ptr[j + 1]; h++)
        atomicAdd(p.row + r.a.rows[h], 1);
}

__global__ void link_rows(Trace p) {
    int k = blockIdx.x * nt + threadIdx.x;
    auto r = p.r;
    if (k >= r.n) return;
    int j = r.which[k];
    for (int h = r.a.ptr[j]; h < r.a.ptr[j + 1]; h++) {
        int i = r.a.rows[h];
        p.col[p.row[i] + atomicAdd(p.next + i, 1)] = k;
    }
}

__global__ void step_weights(Trace p) {
    int i = (blockIdx.x * nt + threadIdx.x) >> 5;
    if (i >= p.r.a.m) return;
    double d = 0.;
    for (int k = p.row[i] + (threadIdx.x & 31); k < p.row[i + 1]; k += 32)
        d += p.mass[p.col[k]];
    d = warp_sum(d);
    if (!(threadIdx.x & 31)) {
        if (!(d > 0.) || !isfinite(d)) atomicMax(&p.motion->bad, 1);
        p.ty[i] = .997 * p.r.e.p0[i] / fmax(d, 1.e-15);
        p.y[i] = p.r.e.p[i];
    }
}

__global__ void start_segment(Trace p) {
    int k = blockIdx.x * nt + threadIdx.x;
    if (k < p.r.n) p.start[k] = p.x[k];
    if (k < p.r.a.m) p.anchor[k] = p.y[k];
}

// The diagonal metric follows the Schur test with positive vectors
// (x + bias)^.45 and p0. Recompute it whenever the incidence changes.
__global__ void cover_x(Trace p, double s, double alpha) {
    int k = (blockIdx.x * nt + threadIdx.x) >> 5;
    if (k >= p.r.n) return;
    int j = p.r.which[k];
    double v = 0.;
    for (int h = p.r.a.ptr[j] + (threadIdx.x & 31); h < p.r.a.ptr[j + 1]; h += 32)
        v += p.y[p.r.a.rows[h]];
    v = warp_sum(v);
    if (!(threadIdx.x & 31)) {
        double a = p.x[k];
        double u = fmax(0., a + p.tx[k] * s * (v - p.r.a.cost[j]));
        double z = p.reflect[k] = 2. * u - a;
        p.x[k] = alpha > 0. ? z + alpha * (p.start[k] - z) : u;
    }
}

__global__ void cover_y(Trace p, double s, double alpha) {
    int i = (blockIdx.x * nt + threadIdx.x) >> 5;
    if (i >= p.r.a.m) return;
    double d = 0.;
    for (int k = p.row[i] + (threadIdx.x & 31); k < p.row[i + 1]; k += 32)
        d += p.reflect[p.col[k]];
    d = warp_sum(d);
    if (!(threadIdx.x & 31)) {
        double a = p.y[i];
        double u = fmax(0., a + p.ty[i] * s * (1. - d));
        double z = 2. * u - a;
        p.y[i] = alpha > 0. ? z + alpha * (p.anchor[i] - z) : u;
    }
}

__global__ void displacements(Trace p) {
    int k = blockIdx.x * nt + threadIdx.x;
    if (k < p.r.n) {
        double d = p.x[k] - p.start[k];
        atomicAdd(&p.motion->sx, d * d / p.tx[k]);
        p.r.e.x[p.r.which[k]] = p.x[k];
    }
    if (k < p.r.a.m) {
        double d = p.y[k] - p.anchor[k];
        atomicAdd(&p.motion->sy, d * d / p.ty[k]);
        p.r.e.p[k] = p.y[k];
    }
}

__global__ void renew(Reduced r, double margin, bool finish) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.a.n) return;
    double d = (r.a.cost[j] - bundle(r.a, j, r.e.p)) / r.e.w[j];
    if (!isfinite(d) || !isfinite(r.e.x[j])) atomicMax(&r.ex->bad, 8);
    r.e.eligible[j] = r.e.x[j] > 0. || (finish ? d : fmin(d, r.e.slack[j])) < margin;
    r.e.slack[j] = d;
}

inline bool track(Reduced r, int cap) {
    int m = r.a.m;
    Buffer<int> row(m + 1), col(40 * cap), next(m);
    Buffer<double> x(cap), start(cap), y(m), anchor(m), rx(cap), tx(cap), ty(m), mass(cap);
    Buffer<Activity> motion(1);
    size_t bytes = 0;
    checked(cub::DeviceScan::ExclusiveSum(nullptr, bytes, row.p, row.p, m + 1));
    Buffer<unsigned char> scratch(std::max(size_t(1), bytes));
    double T = .03;
    for (int k = 0; k < 20; k++) {
        collect<<<blocks(r.a.n), nt>>>(r, cap);
        Exchange e;
        checked(cudaMemcpy(&e, r.ex, sizeof(e), cudaMemcpyDeviceToHost));
        if (e.bad || !e.n || e.n > cap) return false;
        r.n = e.n;
        Trace p{r, row.p, col.p, next.p, x.p, start.p, y.p, anchor.p, rx.p, tx.p, ty.p, mass.p, motion.p};
        int b = blocks(std::max(m, r.n));
        row.zero_async(m + 1);
        next.zero_async(m);
        motion.zero_async(1);
        link_counts<<<blocks(r.n), nt>>>(p, std::max(.002, .04 * std::pow(.67, k)));
        checked(cub::DeviceScan::ExclusiveSum(scratch.p, bytes, row.p, row.p, m + 1));
        link_rows<<<blocks(r.n), nt>>>(p);
        step_weights<<<blocks(m * 32), nt>>>(p);
        for (int j = 0; j < (k < 5 ? 1 : 3); j++) {
            if (j) motion.zero_async(1);
            start_segment<<<b, nt>>>(p);
            for (int l = 1; l <= 150; l++) {
                double alpha = l == 150 ? 0. : 1. / (l + 1.);
                cover_x<<<blocks(r.n * 32), nt>>>(p, 1. / T, alpha);
                cover_y<<<blocks(m * 32), nt>>>(p, T, alpha);
            }
            displacements<<<b, nt>>>(p);
            auto d = motion.get();
            if (d.bad || !std::isfinite(d.sx + d.sy)) return false;
            double rate = std::sqrt(std::sqrt(d.sy) / std::max(1.e-20, T * std::sqrt(d.sx)));
            T = std::min(.8, std::max(1.e-5, T * std::min(2.5, std::max(.4, rate))));
        }
        bool finish = k == 19;
        reset<<<1, 1>>>(r);
        renew<<<blocks(r.a.n), nt>>>(r, finish ? .003 : std::max(1.e-4, .007 * std::pow(.77, k)), finish);
    }
    return true;
}

// Reopen the complementarity pairs with positive product while preserving
// x - h*z. Evaluate the smaller coordinate by the product to avoid cancellation.
__device__ inline void open_barrier(Vector t, int j, double delta, double h) {
    constexpr double mu = 3.e-6;
    double w = .5 * (fabs(delta) + sqrt(delta * delta + 4. * mu * h));
    t.x[j] = delta >= 0. ? w : mu * h / w;
    t.z[j] = delta >= 0. ? mu / w : w / h;
}

__global__ void warm_rows(Reduced r) {
    int i = blockIdx.x;
    double q = 0.;
    for (int k = r.a.row[i] + threadIdx.x; k < r.a.row[i + 1]; k += nt)
        q += r.e.x[r.a.index[k]];
    q = sum_row(q);
    if (!threadIdx.x) {
        double h = r.scale() / r.e.p0[i], y = r.e.p[i] / r.scale();
        r.P[i] = 0.;
        r.ref[i] = r.pt.y[i] = y;
        open_barrier(r.pt, r.n + i, q - 1. - h * y, h);
    }
}

__global__ void warm_columns(Reduced r) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.n) return;
    int k = r.which[j];
    double h = 15. * r.scale() / r.e.w[k];
    open_barrier(r.pt, j, r.e.x[k] - h * (r.cost(j) - r.at(j, r.pt.y)), h);
}
