#pragma once
#include <cmath>

// The diagonal updates materialize a full pair at the native observation
// cadence. Other cadences use the ordinary HPR controller. These are limits
// on optional work. The caller still supplies the overall stopping settings.
namespace ihpr_policy {
constexpr int check_interval = 150;
constexpr int face_pair_limit = 120000;
constexpr int projection_stage = 600;
// Start trials only inside the face budget. Allow one complete final
// continuation, always inside the caller's hard pair and time limits.
constexpr int projection_limit(int start,int max_iter) {
    const int end=start+4*projection_stage;
    return max_iter<end ? max_iter : end;
}
constexpr double face_time_limit = 40.;
constexpr double face_time_fraction = .25;
constexpr double price_repair_threshold = 1.;
// Eliminating costly epigraphs can inflate the reduced cost norm by
// several orders of magnitude. Continue the same pair sequence in that case.
constexpr bool amplified(bool diagonal, int reduced_rows, int rows,
                         double reduced_cost, double original_cost) {
    return diagonal && reduced_rows < rows && original_cost >= 1. &&
           reduced_cost >= 1024. * original_cost;
}
// Inner convergence is provisional until the original KKT observation.
constexpr bool optimal_output(double kkt,double gap,double tolerance) {
    return kkt>=0. && gap>=0. && kkt<=tolerance && gap<=tolerance;
}

// Prox of the complementarity loss on the legal price cone. An absent
// endpoint forbids its sign even when the penalty has reached zero.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double price(double raw,double x,double l,double u,double mu) {
    if (!std::isfinite(raw) || !std::isfinite(x)) return NAN;
    if (raw==0.) return 0.;
    double bound=raw>0.?l:u;
    if (!std::isfinite(bound)) return 0.;
    double loss=raw>0.?x-l:u-x;
    double delta=loss>0.?mu*loss:0.;
    return raw>0. ? (raw>delta ? raw-delta : 0.) : (raw< -delta ? raw+delta : 0.);
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline double support(double z,double l,double u) {
    return z==0. ? 0. : z>0. ? l : u;
}

// Quantities used for selecting a full-product diagonal epoch. Entries are
// the reduced matrix dimensions and norms, never a model identifier. A
// decline leaves the standard spectral estimate and sieving policy intact.
struct MotionProfile {
    int rows, columns;
    long long nonzeros;
    double scaled_rhs, scaled_cost;
    double original_rhs, original_cost, offset;

    constexpr bool eligible() const {
        if (rows < 4096 || columns < 4096 || rows > (1 << 21) || columns > (1 << 21) ||
            nonzeros > (1 << 22))
            return false;
        if (!(scaled_rhs > .5 && scaled_cost > .1 && original_cost > 4.)) return false;
        // Avoid a tall-system step when an offset dominates the scaled cost.
        if (rows > columns && offset != 0. && original_cost < .1 * original_rhs) return false;
        // Reserve the high-cost regime for sparse, wide masters.
        return original_cost < 1.e6 * original_rhs ||
               (columns > 1.5 * rows && nonzeros <= 5LL * columns && original_rhs > 1. &&
                original_cost < 1.e9 * original_rhs);
    }

    constexpr double primal_scale() const {
        if (rows > 1.5 * columns) return .125;
        if (columns > 1.5 * rows && original_cost > 1000. * original_rhs) {
            // Moderate the step when the linear cost nearly cancels a fixed contribution.
            return original_cost >= 1.e6 * original_rhs ? 16. : 64.;
        }
        return 1.;
    }
};
} // namespace ihpr_policy
