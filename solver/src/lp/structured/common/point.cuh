#pragma once
#include "device.cuh"
#include "../../../common/lp_clock.h"
#include "../../presolve/row_sparsify_device.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace ihpr_cert {
using HostVector = std::unique_ptr<double, decltype(&std::free)>;

inline HostVector download(const double *source, int count) {
    if (!source || count <= 0) throw std::invalid_argument("invalid certificate vector");
    const auto bytes = size_t(count) * sizeof(double);
    HostVector host(static_cast<double *>(std::malloc(bytes)), &std::free);
    if (!host) throw std::bad_alloc();
    ihpr_device::checked(cudaMemcpy(host.get(), source, bytes, cudaMemcpyDeviceToHost));
    return host;
}

// Call only after validation on the full model in original coordinates.
// Publish all three vectors together. A failed copy leaves the output empty
// so the ordinary presolver can still take ownership of the original upload.
inline void publish(HPRLP_results &out, const HPRLP_solution_summary &summary, const double *x,
                    const double *y, const double *z, int n, int m) {
    if (out.x || out.y || out.z || !summary.valid) throw std::logic_error("invalid certificate handoff");
    if (ihpr_time::active) {
        ihpr_device::checked(cudaDeviceSynchronize());
        ihpr_time::recovered();
    }
    auto primal = download(x, n);
    auto rows = download(y, m);
    auto bounds = download(z, n);
    out.x = primal.release();
    out.y = rows.release();
    out.z = bounds.release();
    out.primal_obj = summary.primal_objective;
    out.gap = summary.objective_gap;
    out.residuals = std::max({summary.primal_residual, summary.dual_residual, out.gap});
    std::strcpy(out.status, "OPTIMAL");
}
} // namespace ihpr_cert
