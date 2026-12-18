#ifndef HPRLP_INTERNAL_SOLVER_OUTPUT_H
#define HPRLP_INTERNAL_SOLVER_OUTPUT_H

#include "../../lp/state/model.cuh"

#include <limits>
#include <memory>
#include <streambuf>

struct HPRLP_finite_abs_range {
    bool has_value = false;
    bool has_negative_infinity = false;
    bool has_positive_infinity = false;
    HPRLP_FLOAT minimum = std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_FLOAT maximum = 0.0;
};

struct HPRLP_numerical_ranges {
    HPRLP_finite_abs_range A;
    HPRLP_finite_abs_range AL;
    HPRLP_finite_abs_range AU;
    HPRLP_finite_abs_range l;
    HPRLP_finite_abs_range u;
    HPRLP_finite_abs_range c;
};

#include "../../../include/ihpr/lp_diagnostics.hpp"

struct HPRLP_solution_summary {
    bool valid = false;
    HPRLP_FLOAT primal_objective =
        std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    HPRLP_FLOAT dual_objective =
        std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    HPRLP_FLOAT objective_gap =
        std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_FLOAT primal_residual =
        std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_FLOAT dual_residual =
        std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_lifted lifted;
};

void print_solver_banner();
void print_solver_parameters(const HPRLP_parameters *param);
void print_solver_parameters(const HPRLP_parameters *param,
                             const char *device_description);
HPRLP_solution_summary evaluate_solution_summary(
    const LP_info_cpu *model, const HPRLP_results &result);
// A reduced optimum is provisional. Preserve limits, certificates and
// diagnostic vectors when the original-model acceptance check fails.
void hprlp_guard_optimum(HPRLP_results&, int rows, double tolerance, bool valid);
namespace ihpr_price { struct Report; }
HPRLP_results hprlp_solve_with_audit(const LP_info_cpu*, const HPRLP_parameters*, ihpr_price::Report*,
                                     HPRLP_lifted* = nullptr);
void print_solution_summary(const HPRLP_results &result,
                            const HPRLP_solution_summary &summary);
void print_numerical_ranges(const LP_info_cpu *model, const char *stage);
void print_numerical_ranges(const HPRLP_numerical_ranges &ranges,
                            const char *stage);

// A file call has an independent console. Direct LP clients retain the
// existing progress stream. Each caller restores its previous selection.
namespace ihpr::detail {
inline thread_local bool unified_lp_log = false;
}

// Filters informational stdout in normal mode while retaining the public
// progress table, compact summary, dimensions, and errors.  Debug mode is a
// zero-overhead pass-through.
class HPRLP_scoped_output_filter {
public:
    explicit HPRLP_scoped_output_filter(bool print_debug_info);
    ~HPRLP_scoped_output_filter();
    HPRLP_scoped_output_filter(const HPRLP_scoped_output_filter &) = delete;
    HPRLP_scoped_output_filter &operator=(const HPRLP_scoped_output_filter &) = delete;

private:
    std::streambuf *original_ = nullptr;
    std::unique_ptr<std::streambuf> filter_;
};

#endif
