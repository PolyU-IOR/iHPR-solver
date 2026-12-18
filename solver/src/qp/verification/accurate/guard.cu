// Optional CUDA confirmation for tentative passes. Binary64 interval
// enclosures include discarded expansion terms and product underflow.
// No vector recovery, solver linkage, replay dependency or host arithmetic.
#include "guard.cuh"
#include <math_constants.h>
#include <cmath>

namespace gd::accurate {
namespace {

constexpr int threads = 128;
constexpr int max_blocks = 2048;

struct Bounds {
    double lo, hi;
    __device__ bool valid() const {
        return isfinite(lo) && isfinite(hi) && lo <= hi;
    }
    __device__ double min_abs() const {
        return lo > 0 ? lo : hi < 0 ? -hi : 0.;
    }
    __device__ double max_abs() const {
        return fmax(fabs(lo), fabs(hi));
    }
};

struct Pair { double value, error; };

// Knuth TwoSum. All additions use explicit nearest-even operations.
// This version also works when cancellation reverses operand magnitudes.
__device__ __forceinline__ Pair two_sum(double a, double b) {
    const double s = __dadd_rn(a, b);
    const double y = __dsub_rn(s, a);
    const double x = __dsub_rn(s, y);
    return {s, __dadd_rn(__dsub_rn(a, x), __dsub_rn(b, y))};
}

// The exact quantity lies within radius of the real sum main + tail.
struct Sum {
    double main, tail, radius;

    __device__ void add(double v) {
        Pair a = two_sum(main, v);
        Pair b = two_sum(tail, a.error);
        Pair c = two_sum(a.value, b.value);
        main = c.value;
        tail = c.error;
        radius = __dadd_ru(radius, fabs(b.error));
    }
    __device__ void product(double a, double b) {
        double p = __dmul_rn(a, b);
        double l = __fma_rd(a, b, -p);
        double h = __fma_ru(a, b, -p);
        add(p);
        add(l);
        // The FMA residual may fall between two subnormal numbers.
        radius = __dadd_ru(radius, __dsub_ru(h, l));
    }
    __device__ void merge(const Sum &b, bool subtract = false) {
        add(subtract ? -b.main : b.main);
        add(subtract ? -b.tail : b.tail);
        radius = __dadd_ru(radius, b.radius);
    }
    __device__ void scaled(double factor, const Sum &b) {
        product(factor, b.main);
        product(factor, b.tail);
        radius = __dadd_ru(radius, __dmul_ru(fabs(factor), b.radius));
    }
    __device__ Bounds bounds() const {
        return {__dsub_rd(__dadd_rd(main, tail), radius),
                __dadd_ru(__dadd_ru(main, tail), radius)};
    }
};

__device__ Sum row(Mat m, size_t i, const double *v) {
    Sum result{};
    for (size_t j = m.row_ptr[i]; j < m.row_ptr[i+1]; ++j)
        result.product(m.values[j], v[m.col_ind[j]]);
    return result;
}

// Upward bound on a tail norm. The scale may increase while reading
// the primal rows. For dual tails initialize it with the peak modulus.
struct Tail {
    double scale, squares;
    __device__ void append(double x) {
        if (x == 0) return;
        if (x > scale) {
            double r = __ddiv_ru(scale, x);
            squares = __dadd_ru(1., __dmul_ru(squares, __dmul_ru(r, r)));
            scale = x;
        } else {
            double r = __ddiv_ru(x, scale);
            squares = __dadd_ru(squares, __dmul_ru(r, r));
        }
    }
    __device__ double upper() const {
        return __dmul_ru(scale, __dsqrt_ru(squares));
    }
};

__device__ bool interval_ok(double l, double u) {
    return l <= u && l < CUDART_INF && u > -CUDART_INF;
}

__device__ bool within(double high, double low_scale, double tolerance) {
    const double den = __dadd_rd(1., low_scale);
    const double limit = __dmul_rd(tolerance, den);
    return isfinite(high) && high >= 0 && isfinite(low_scale) &&
           low_scale >= 0 && isfinite(den) && isfinite(limit) && high <= limit;
}

struct Record {
    Sum primal, dual;
    double infeas, pscale, stationarity, dscale;
    int bad;

    __device__ bool valid() const {
        return !bad && primal.bounds().valid() && dual.bounds().valid() &&
               isfinite(infeas) && isfinite(pscale) &&
               isfinite(stationarity) && isfinite(dscale);
    }
    __device__ void reduce(const Record &b) {
        if (!valid() || !b.valid()) {
            bad = 1;
            return;
        }
        primal.merge(b.primal);
        dual.merge(b.dual);
        infeas = fmax(infeas, b.infeas);
        pscale = fmax(pscale, b.pscale);
        stationarity = fmax(stationarity, b.stationarity);
        dscale = fmax(dscale, b.dscale);
    }
    __device__ bool support(double price, double l, double u) {
        if (!interval_ok(l, u) || !isfinite(price)) return false;
        if (price == 0.) return true;
        const double endpoint = price > 0 ? l : u;
        if (!isfinite(endpoint)) return false;
        dual.product(price, endpoint);
        return true;
    }
    __device__ bool column(Model p, Point a, size_t j) {
        const double x = a.x[j], z = a.z[j], c = p.c[j];
        if (!isfinite(x) || !isfinite(c) || x < p.l[j] || x > p.u[j] ||
            !support(z, p.l[j], p.u[j])) return false;

        Sum q = row(p.Q, j, a.x);
        Sum residual = row(p.AT, j, a.y);
        Bounds qx = q.bounds(), aty = residual.bounds();
        if (!qx.valid() || !aty.valid()) return false;
        dscale = fmax(dscale, fmax(fabs(c), fmax(qx.min_abs(), aty.min_abs())));
        residual.merge(q, true);
        residual.add(z);
        residual.add(-c);
        Bounds err = residual.bounds();
        if (!err.valid()) return false;
        stationarity = fmax(stationarity, err.max_abs());

        Sum half{};
        double factor = __dmul_rn(.5, x);
        if (__dadd_rn(factor, factor) == x) {
            half.scaled(factor, q);
        } else {
            // Avoid losing a low bit when halving a tiny x.
            Sum whole{};
            whole.scaled(x, q);
            half.scaled(.5, whole);
        }
        if (!half.bounds().valid()) return false;
        primal.merge(half);
        primal.product(c, x);
        dual.merge(half, true);
        return true;
    }
    __device__ bool linear(Model p, Point a, size_t i) {
        double l = p.AL[i], u = p.AU[i];
        if (!support(a.y[i], l, u)) return false;
        Sum ax = row(p.A, i, a.x);
        Bounds v = ax.bounds();
        if (!v.valid()) return false;
        pscale = fmax(pscale, v.min_abs());
        if (isfinite(l)) {
            pscale = fmax(pscale, fabs(l));
            Sum r = ax;
            r.add(-l);
            Bounds error = r.bounds();
            if (!error.valid()) return false;
            infeas = fmax(infeas, -error.lo);
        }
        if (isfinite(u)) {
            pscale = fmax(pscale, fabs(u));
            ax.add(-u);
            Bounds error = ax.bounds();
            if (!error.valid()) return false;
            infeas = fmax(infeas, error.hi);
        }
        return true;
    }
    __device__ bool cone(Model p, Point a, size_t i) {
        const size_t b = p.row_cone_offsets[i], e = p.row_cone_offsets[i+1];
        if (b >= e || e > p.A.nrow) return false;
        Tail primal_tail{}, dual_tail{};
        for (size_t j = b+1; j < e; ++j) {
            if (!isfinite(a.y[j])) return false;
            dual_tail.scale = fmax(dual_tail.scale, fabs(a.y[j]));
        }
        double head_lo = 0.;
        for (size_t j = b; j < e; ++j) {
            const double shift = p.soc_rhs[j], price = a.y[j];
            if (!isfinite(shift) || !isfinite(price) ||
                p.AL[j] != -CUDART_INF || p.AU[j] != CUDART_INF) return false;
            Sum ax = row(p.A, j, a.x);
            Bounds v = ax.bounds();
            if (!v.valid()) return false;
            pscale = fmax(pscale, fmax(fabs(shift), v.min_abs()));
            dual.product(shift, price);
            ax.add(-shift);
            Bounds w = ax.bounds();
            if (!w.valid()) return false;
            if (j == b) {
                head_lo = w.lo;
            } else {
                primal_tail.append(w.max_abs());
                dual_tail.append(fabs(price));
            }
        }
        double h = primal_tail.upper(), hdual = dual_tail.upper();
        if (!isfinite(h) || !isfinite(hdual) || a.y[b] < hdual) return false;
        double half = __dsub_ru(__dmul_ru(.5, h), __dmul_rd(.5, head_lo));
        if (!isfinite(half)) return false;
        infeas = fmax(infeas, fmax(-head_lo, half));
        return true;
    }
    __device__ bool accepted(double offset, double tol) const {
        if (!(tol > 0) || !isfinite(tol) || !isfinite(offset) || !valid()) return false;
        Sum difference = primal, objective = primal;
        difference.merge(dual, true);
        objective.add(offset);
        Bounds gap = difference.bounds();
        if (!gap.valid() || !objective.bounds().valid()) return false;
        double scale = fmax(primal.bounds().min_abs(), dual.bounds().min_abs());
        return within(gap.max_abs(), scale, tol) &&
               within(infeas, pscale, tol) && within(stationarity, dscale, tol);
    }
};

__device__ void fold(Record value, Record *work) {
    const int k = threadIdx.x;
    work[k] = value;
    __syncthreads();
    for (int step = threads/2; step; step /= 2) {
        if (k < step) work[k].reduce(work[k+step]);
        __syncthreads();
    }
}

__global__ void inspect(Model p, Point a, size_t count, Record *partial) {
    __shared__ Record work[threads];
    Record r{};
    const size_t cones = p.num_row_cones;
    const size_t first = cones ? p.row_cone_offsets[0] : p.A.nrow;
    if (first > p.A.nrow || cones > p.A.nrow-first ||
        (cones && p.row_cone_offsets[cones] != p.A.nrow)) r.bad = 1;
    for (size_t i = idx(); i < count && !r.bad; i += size_t(blockDim.x)*gridDim.x) {
        if (i < p.Q.ncol && !r.column(p, a, i)) r.bad = 1;
        if (i < first) {
            if (!r.linear(p, a, i)) r.bad = 1;
        } else if (i-first < cones && !r.cone(p, a, i-first)) r.bad = 1;
    }
    fold(r, work);
    if (!threadIdx.x) partial[blockIdx.x] = work[0];
}

__global__ void finish(const Record *partial, int n, double offset, double tol,
                       int *verdict) {
    __shared__ Record work[threads];
    Record r{};
    for (int k = threadIdx.x; k < n; k += threads) r.reduce(partial[k]);
    fold(r, work);
    if (!threadIdx.x) *verdict = int(work[0].accepted(offset, tol));
}

} // namespace

void enqueue(const Model &p, Point a, double tolerance, int *verdict, Pool &scratch) {
    size_t n = p.Q.ncol, m = p.A.nrow;
    require(n && n < INT_MAX && m < INT_MAX && p.Q.nrow == n &&
            p.A.ncol == n && p.AT.nrow == n && p.AT.ncol == m &&
            !p.num_var_cones && p.num_row_cones <= m &&
            (!p.num_row_cones || (p.row_cone_offsets && p.soc_rhs)) &&
            p.l && p.u && p.c && (!m || (p.AL && p.AU && a.y)) &&
            a.x && a.z && verdict, "unsupported confirmation shape");
    const size_t items = std::max(n, m);
    int grid = std::min(max_blocks, blocks(items, threads));
    auto *partial = scratch.alloc<Record>(grid);
    inspect<<<grid, threads>>>(p, a, items, partial);
    cuda_ok(cudaGetLastError());
    finish<<<1, threads>>>(partial, grid, p.obj_constant, tolerance, verdict);
    cuda_ok(cudaGetLastError());
}

bool confirm(const Model &p, Point a, double tolerance) {
    Pool scratch;
    int *decision = scratch.alloc<int>(1);
    enqueue(p, a, tolerance, decision, scratch);
    return read_control(decision) == 1;
}

} // namespace gd::accurate
