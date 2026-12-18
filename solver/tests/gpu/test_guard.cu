// One optional synthetic GPU check per invocation. No file or solver needed.
#include "../../src/qp/verification/accurate/guard.cuh"
#include <math_constants.h>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace gd;

__global__ void fixture(Model p, Point a, int which) {
    for (size_t j = 0; j < p.Q.ncol; ++j) {
        p.c[j] = a.x[j] = a.z[j] = 0.;
        p.l[j] = -CUDART_INF;
        p.u[j] = CUDART_INF;
    }
    p.Q.values[0] = 1.;
    if (which == 10) {
        // A free, strictly convex QP with no rows.
        p.Q.row_ptr[1] = 1;
        p.Q.col_ind[0] = 0;
        a.x[0] = 1.;
        p.c[0] = -1.;
        return;
    }
    // Five unit terms in the equality, one lower row and a translated
    // Lorentz block (2,0,2*x[5]). The last column spans a second CTA.
    for (size_t j = 0; j <= p.Q.ncol; ++j) {
        p.Q.row_ptr[j] = j > 5;
        p.AT.row_ptr[j] = j < 7 ? j : 7;
    }
    p.Q.col_ind[0] = 5;
    for (int j = 0; j < 5; ++j) {
        p.A.col_ind[j] = j;
        p.AT.col_ind[j] = 0;
        p.A.values[j] = p.AT.values[j] = 1.;
        p.AL[j] = -CUDART_INF;
        p.AU[j] = CUDART_INF;
        a.y[j] = p.soc_rhs[j] = 0.;
    }
    p.A.row_ptr[0] = 0;
    p.A.row_ptr[1] = 5;
    p.A.row_ptr[2] = p.A.row_ptr[3] = p.A.row_ptr[4] = 6;
    p.A.row_ptr[5] = 7;
    p.A.col_ind[5] = 6;
    p.A.col_ind[6] = 5;
    p.AT.col_ind[5] = 4;
    p.AT.col_ind[6] = 1;
    p.A.values[5] = p.AT.values[6] = 1.;
    p.A.values[6] = p.AT.values[5] = 2.;
    p.AL[0] = p.AU[0] = 0.;
    p.AL[1] = 2.;
    p.row_cone_offsets[0] = 2;
    p.row_cone_offsets[1] = 5;
    p.soc_rhs[2] = -2.;
    a.x[0] = 0x1p400;
    a.x[1] = 0x1p200;
    a.x[3] = -a.x[0];
    a.x[4] = -a.x[1];
    a.x[5] = 1.;
    p.c[5] = -2.;
    a.y[2] = .5;
    a.y[4] = -.5;
    a.x[6] = p.c[6] = a.y[1] = 2.;
    a.x[128] = p.l[128] = 3.;
    p.c[128] = a.z[128] = 1.;

    switch (which) {
    case 1: a.x[2] = 1.; break; // lost unit in signed equality
    case 2: a.y[3] = 0x1p-600; break; // dual outside by a tiny square
    case 3: a.x[128] = 4.; break; // gap only
    case 4: p.c[127] = 1.; break; // stationarity only
    case 5: p.A.values[3] = p.AT.values[3] = CUDART_NAN; break;
    case 6: a.z[127] = 0x1p-1022; break; // infinite support
    case 7:
        a.x[128] = 0x1.fffffffffffffp1023;
        p.c[128] = a.z[128] = 2.; // finite inputs, objective overflow
        break;
    case 8:
        a.x[2] = 0x1p-30; // uncertainty still safely below tolerance
        p.AL[1] = -CUDART_INF;
        p.AU[1] = 2.;
        p.c[6] = a.y[1] = -2.; // upper-active interval
        break;
    case 9:
        p.c[5] = p.Q.values[0] = a.y[2] = a.y[4] = 0.;
        a.x[5] = 2.; // cone primal error only
        break;
    }
}

__global__ void compare(int which, const int *observed, int *failed) {
    const int expected = int(which == 0 || which == 8 || which == 10);
    *failed = int(*observed != expected);
}
} // namespace

int main(int argc, char **argv) try {
    using namespace gd;
    if (argc != 2) return 2;
    char *end = nullptr;
    long id = std::strtol(argv[1], &end, 10);
    if (end == argv[1] || *end || id < 0 || id > 10) return 2;
    const size_t n = id == 10 ? 1 : 129;
    const size_t m = id == 10 ? 0 : 5;
    const size_t nz = id == 10 ? 0 : 7;
    Pool data, scratch;
    Model p{};
    p.Q = data.matrix(n, n, 1);
    p.A = data.matrix(m, n, nz);
    p.AT = data.matrix(n, m, nz);
    p.c = data.alloc<double>(n);
    p.l = data.alloc<double>(n);
    p.u = data.alloc<double>(n);
    p.AL = data.alloc<double>(m);
    p.AU = data.alloc<double>(m);
    if (m) {
        p.num_row_cones = 1;
        p.row_cone_offsets = data.alloc<size_t>(2);
        p.soc_rhs = data.alloc<double>(m);
    }
    Point a = point(data, p);
    int *decision = data.alloc<int>(1);
    int *failure = data.alloc<int>(1);
    fixture<<<1, 1>>>(p, a, int(id));
    cuda_ok(cudaGetLastError());
    accurate::enqueue(p, a, 1.e-6, decision, scratch);
    compare<<<1, 1>>>(int(id), decision, failure);
    cuda_ok(cudaGetLastError());
    int status = read_control(failure);
    std::printf("{\"mode\":\"guard\",\"size\":%ld,\"bad\":%d}\n", id, status);
    return status;
} catch (const std::exception &e) {
    std::fprintf(stderr, "guard test failed (%s)\n", e.what());
    return 2;
}
