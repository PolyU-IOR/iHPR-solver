#pragma once
#include "../../corrections/difference_rows.cuh"
#include "column_newton.cuh"

namespace ihpr_newton {
struct ShortRows {
    LP_info_gpu reduced{};
    ihpr_difference::Reduction map;
    WorkingCopy copy;
    ShortRows() = default;
    ShortRows(const ShortRows &) = delete;

    ~ShortRows() {
        // c and the box are borrowed only after row removal is complete.
        reduced.c = reduced.l = reduced.u = nullptr;
        free_lp_info_on_error(&reduced);
    }

    bool build(const LP_info_gpu &raw) {
        if (raw.m < 4096 || raw.m > 4000000 || raw.n <= 0 || raw.m < 2LL * raw.n || !raw.A ||
            raw.A->rowPtr64 || raw.A->colIndex64 || !raw.A->rowPtr || !raw.A->colIndex || !raw.A->value ||
            raw.A->numElements <= 0 || raw.A->numElements > 4LL * raw.m)
            return false;
        auto &d = reduced;
        d.m = raw.m;
        d.n = raw.n;
        d.obj_constant = raw.obj_constant;
        d.A = new sparseMatrix{};
        d.A->row = d.m;
        d.A->col = d.n;
        d.A->numElements = raw.A->numElements;
        replicate(d.A->rowPtr, raw.A->rowPtr, size_t(d.m) + 1);
        replicate(d.A->colIndex, raw.A->colIndex, d.A->numElements);
        replicate(d.A->value, raw.A->value, d.A->numElements);
        replicate(d.AL, raw.AL, d.m);
        replicate(d.AU, raw.AU, d.m);
        map.reduce(d);
        if (!map.before) return false;
        d.l = raw.l;
        d.u = raw.u;
        d.c = raw.c;
        return copy.scale(d);
    }

    void restore(double *x, double *y, double *z, double *original_y) {
        copy.restore(x, y, z);
        checked(cudaMemsetAsync(original_y, 0, sizeof(double) * map.before));
        ihpr_difference::scatter<<<blocks(map.after), nt>>>(map.after, map.row_map.p, y, original_y);
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_newton
