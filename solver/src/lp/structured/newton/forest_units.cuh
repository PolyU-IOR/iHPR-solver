#pragma once
#include "forest_factor.cuh"

namespace ihpr_newton::forest {
struct Survey {
    int eq, free, boxed, large, priced, bad;
};

__global__ void classify(Box a, Survey *t) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < a.m && a.b[i] == a.h[i]) atomicAdd(&t->eq, 1);
    if (i >= a.n) return;
    double u = a.u[i], l = a.l[i], c = a.c[i];
    if (c < 0. || !isfinite(c) || l > u) atomicExch(&t->bad, 1);
    if (c > 0.) atomicAdd(&t->priced, 1);
    if (u == INFINITY && l == -INFINITY)
        atomicAdd(&t->free, 1);
    else if (isfinite(u) && l == 0.) {
        atomicAdd(&t->boxed, 1);
        if (u >= 1000.) atomicAdd(&t->large, 1);
    }
}

inline bool plausible(const LP_info_gpu &raw) {
    auto n = raw.n, m = raw.m;
    if (m < 1 || m > max_n || n > 4000000 || n < 2LL * m || !raw.A || raw.A->numElements > 4LL * n ||
        raw.A->numElements < 1 || raw.obj_constant != 0.)
        return false;
    Box b{raw.l, raw.u, raw.AL, raw.AU, raw.c, n, m};
    Buffer<Survey> t(1);
    t.zero_async(1);
    classify<<<blocks(n), nt>>>(b, t.p);
    checked(cudaGetLastError());
    auto h = t.get();
    return !h.bad && h.eq * 2 >= m && h.boxed + h.free == n && h.free && h.priced * 4 >= n &&
           h.large * 2 >= n;
}
} // namespace ihpr_newton::forest
