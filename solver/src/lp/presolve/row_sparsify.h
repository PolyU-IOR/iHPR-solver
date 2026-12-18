#ifndef HPRLP_ROW_SPARSIFY_H
#define HPRLP_ROW_SPARSIFY_H

#include "../state/model.cuh"
#include "../../reporting/lp/solver_output.h"
#include <memory>
#include <string>
#include <vector>

namespace hprlp { namespace row_sparsify {
enum class Backend { Off, Cpu, Gpu };
struct Options {
    Backend backend = Backend::Gpu;
    int max_chain = INT32_MAX;
    int max_candidates = 1000000;
    std::int64_t max_pair_entries = 0; // 0: four times input nnz, saturating.
    int device = 0;
    double min_gain = 0.01; // Whole-model nnz reduction required before allocation.
};
struct Edge { int row, parent, alpha; };
struct ModelDeleter { void operator()(LP_info_cpu*) const; };
struct Stage {
    const LP_info_cpu* source = nullptr;
    std::unique_ptr<LP_info_cpu, ModelDeleter> owned;
    std::vector<Edge> edges;
    std::string reason = "off";
    std::int64_t old_nnz = 0, new_nnz = 0;
    int eligible_rows = 0, candidate_pairs = 0, max_depth = 0;
    bool gpu_used = false;
    double screen_seconds = 0, validation_seconds = 0, materialize_seconds = 0, total_seconds = 0;
    const LP_info_cpu* model() const { return owned ? owned.get() : source; }
    bool changed() const { return bool(owned); }
};
Options environment_options(int device);
Stage presolve(const LP_info_cpu*, const Options&);
void print_stage(const Stage&, Backend);
// Restores the row dual only. Primal variables and bound duals are unchanged.
// GPU recovery has a deterministic host fallback on allocation/device failure.
bool postsolve(const Stage&, HPRLP_results*, Backend, int device);
struct Validation {
    HPRLP_solution_summary summary;
    double cone_violation = INFINITY;
    double complementarity = INFINITY;
    bool passes_primal_dual_gap(double tolerance) const;
    bool passed(double tolerance) const;
};
// Checks the saved raw duals without projecting them onto valid signs.
Validation validate_original(const LP_info_cpu*, const HPRLP_results&);
}}
#endif
