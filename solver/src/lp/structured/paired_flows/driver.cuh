#pragma once
#include "../common/point.cuh"
#include "lift.cuh"

namespace ihpr_star::branching {
// Only paired non-ground components with injective common paid-edge
// identifications can use this route. Fail closed on the unmodified LP.
inline bool paired(const LP_info_gpu &raw, double tol, HPRLP_results &result,
                   HPRLP_solution_summary &summary, double budget) {
    if (budget <= 0. || raw.A->numElements >= INT_MAX) return false;
    auto begin = std::chrono::steady_clock::now();
    auto expired = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() >= budget;
    };
    Prepared prep;
    if (!prep.init(raw)) return false;
    Network H;
    if (!H.init(prep) || !H.report.classes || !H.report.demands || H.report.vertices > 1400000 ||
        H.report.arcs > 7500000 || expired())
        return false;
    Pricing oracle;
    oracle.init(H);
    fitting::Fit fit;
    if (!fit.init(H.a.nc)) return false;
    Buffer<int> window(H.a.n);
    Buffer<double> last(H.a.nc);
    last.fill_all();
    bool modified = false;
    int width = 4, step = 0;
    constexpr double schedule[] = {.11, .035, .014, .006, .0024, .001, .0004, .00016, .00006};
    constexpr int counts[] = {50, 55, 50, 44, 36, 28, 24, 22, 20};
    for (int pass = 0; pass < 14 && step < 9; pass++) {
        ihpr_time::Span iteration_time(ihpr_time::Exchange);
        Bounds b;
        Layout l;
        if (width > 24 || expired() || !b.init(H, width, modified ? window.p : nullptr) || !l.init(H, b))
            return false;
        Distribution x;
        x.init(H, b, l);
        checked(cudaMemcpy(x.x.price, last.p, H.a.nc * sizeof(double), cudaMemcpyDeviceToDevice));
        while (step < 9) {
            if (expired() || !fit.optimize(x, l, schedule[step], counts[step]) || !oracle.run(H, b, l, x))
                return false;
            if (oracle.h.grow) {
                checked(
                    cudaMemcpy(window.p, oracle.t.suggest, H.a.n * sizeof(int), cudaMemcpyDeviceToDevice));
                checked(cudaMemcpy(last.p, x.x.price, H.a.nc * sizeof(double), cudaMemcpyDeviceToDevice));
                modified = true;
                width = std::max(width, oracle.h.extra);
                break;
            }
            ++step;
        }
        if (step < 9) continue;
        exchange::Exchange s;
        bool ok = !expired() && s.solve(H, b, l, x, oracle);
        if (!ok || expired()) return false;
        lift::Certificate cert;
        if (!cert.lift(H, b.a, s, int(raw.A->numElements))) return false;
        const auto v = hprlp::row_sparsify::validate_device(&raw, cert.x.p, cert.y.p, cert.z.p);
        auto z = v.summary;
        bool valid = v.summary.lifted.passes(tol);
        if (!valid || expired()) return false;
        summary = z;
        ihpr_cert::publish(result, summary, cert.x.p, cert.y.p, cert.z.p, raw.n, raw.m);
        return true;
    }
    return false;
}
} // namespace ihpr_star::branching
