#include "solver_output.h"
#include "../../../include/ihpr/lp_version.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <streambuf>
#include <string>
#include <vector>

namespace {

bool starts_with(const std::string &text, const char *prefix) {
    return text.compare(0, std::char_traits<char>::length(prefix), prefix) == 0;
}

void summary_matvec(const sparseMatrix *matrix, const HPRLP_FLOAT *x,
                    HPRLP_FLOAT *result) {
    for (int row = 0; row < matrix->row; ++row) {
        HPRLP_FLOAT value = 0.0;
        const auto begin = matrix->rowPtr64 ? matrix->rowPtr64[row] : matrix->rowPtr[row];
        const auto end = matrix->rowPtr64 ? matrix->rowPtr64[row + 1] : matrix->rowPtr[row + 1];
        for (std::int64_t entry = begin; entry < end; ++entry) {
            const auto column = matrix->colIndex64 ? matrix->colIndex64[entry] : matrix->colIndex[entry];
            value += matrix->value[entry] * x[column];
        }
        result[row] = value;
    }
}

void summary_transpose_matvec(const sparseMatrix *matrix,
                              const HPRLP_FLOAT *y,
                              HPRLP_FLOAT *result) {
    std::fill(result, result + matrix->col, 0.0);
    for (int row = 0; row < matrix->row; ++row) {
        const auto begin = matrix->rowPtr64 ? matrix->rowPtr64[row] : matrix->rowPtr[row];
        const auto end = matrix->rowPtr64 ? matrix->rowPtr64[row + 1] : matrix->rowPtr[row + 1];
        for (std::int64_t entry = begin; entry < end; ++entry) {
            const auto column = matrix->colIndex64 ? matrix->colIndex64[entry] : matrix->colIndex[entry];
            result[column] += matrix->value[entry] * y[row];
        }
    }
}

void project_summary_duals(const LP_info_cpu *model,
                           std::vector<HPRLP_FLOAT> *row_dual,
                           std::vector<HPRLP_FLOAT> *col_dual) {
    for (int row = 0; row < model->m; ++row) {
        const bool lower_infinite =
            std::isinf(model->AL[row]) && model->AL[row] < 0.0;
        const bool upper_infinite =
            std::isinf(model->AU[row]) && model->AU[row] > 0.0;
        if (lower_infinite && upper_infinite) {
            (*row_dual)[row] = 0.0;
        } else if (upper_infinite) {
            (*row_dual)[row] = std::max((*row_dual)[row], 0.0);
        } else if (lower_infinite) {
            (*row_dual)[row] = std::min((*row_dual)[row], 0.0);
        }
    }
    for (int col = 0; col < model->n; ++col) {
        const bool lower_infinite =
            std::isinf(model->l[col]) && model->l[col] < 0.0;
        const bool upper_infinite =
            std::isinf(model->u[col]) && model->u[col] > 0.0;
        if (lower_infinite && upper_infinite) {
            (*col_dual)[col] = 0.0;
        } else if (upper_infinite) {
            (*col_dual)[col] = std::max((*col_dual)[col], 0.0);
        } else if (lower_infinite) {
            (*col_dual)[col] = std::min((*col_dual)[col], 0.0);
        }
    }
}

HPRLP_FLOAT conceptual_rhs_norm_squared(const HPRLP_FLOAT *lower,
                                        const HPRLP_FLOAT *upper,
                                        int size) {
    HPRLP_FLOAT squared_norm = 0.0;
    for (int index = 0; index < size; ++index) {
        const HPRLP_FLOAT lower_value =
            std::isfinite(lower[index]) ? std::abs(lower[index]) : 0.0;
        const HPRLP_FLOAT upper_value =
            std::isfinite(upper[index]) ? std::abs(upper[index]) : 0.0;
        const HPRLP_FLOAT value = std::max(lower_value, upper_value);
        squared_norm += value * value;
    }
    return squared_norm;
}

bool is_iteration_row(const std::string &line) {
    const std::size_t first = line.find_first_not_of(' ');
    if (first == std::string::npos || line[first] < '0' || line[first] > '9') {
        return false;
    }
    // Progress rows have eight whitespace-separated numeric fields.  Requiring
    // scientific notation prevents unrelated integer diagnostics from leaking.
    return line.find("e+") != std::string::npos ||
           line.find("e-") != std::string::npos;
}

class HPRLP_quiet_streambuf final : public std::streambuf {
public:
    explicit HPRLP_quiet_streambuf(std::streambuf *destination)
        : destination_(destination) {}

    ~HPRLP_quiet_streambuf() override { flush_pending(); }

protected:
    int overflow(int character) override {
        if (character == traits_type::eof()) return traits_type::not_eof(character);
        append(static_cast<char>(character));
        return character;
    }

    std::streamsize xsputn(const char *data, std::streamsize size) override {
        for (std::streamsize i = 0; i < size; ++i) append(data[i]);
        return size;
    }

    int sync() override {
        destination_->pubsync();
        return 0;
    }

private:
    void append(char character) {
        pending_.push_back(character);
        if (character == '\n') flush_pending();
    }

    bool allowed(const std::string &line) {
        if (ihpr::detail::unified_lp_log)
            return starts_with(line, "Error:") || starts_with(line, "[error]");
        if (line == "\n" || line == "\r\n") {
            in_parameter_block_ = false;
            if (!banner_started_) return false;
            return true;
        }

        if (line == "==================================================================\n") {
            banner_started_ = true;
            return banner_separator_count_++ < 2;
        }
        if (
            starts_with(line, "                          HPR-LP Solver") ||
            starts_with(line, "     Halpern Peaceman-Rachford") ||
            starts_with(line, "     Version: ")) {
            return true;
        }

        if (!banner_started_ && (starts_with(line, "Reading file ") ||
            starts_with(line, "Reading time: ") ||
            starts_with(line, "Original Model:") ||
            starts_with(line, "Preprocessed (GPU-Preprocessor) Model:") ||
            starts_with(line, "Presolved ("))) {
            return true;
        }

        if (starts_with(line, "Solver Parameters:")) {
            in_parameter_block_ = true;
            return true;
        }
        if (in_parameter_block_) {
            return true;
        }

        if (starts_with(line, "Iteration method: ") || starts_with(line, "Recovery: ")) return true;
        if (starts_with(line, " iter     errRp")) return true;
        if (is_iteration_row(line)) return true;

        if (starts_with(line, "Total Time: ")) {
            summary_complete_ = true;
            return true;
        }
        if (!summary_complete_ &&
            (starts_with(line, "=== Solution Summary ===") ||
            starts_with(line, "Status: ") ||
            starts_with(line, "Iterations: ") ||
            starts_with(line, "Primal Objective: ") ||
            starts_with(line, "Dual Objective: ") ||
            starts_with(line, "Objective Gap: ") ||
            starts_with(line, "Primal Residual: ") ||
            starts_with(line, "Dual Residual: "))) {
            return true;
        }

        // Never hide actual failures. Informational [warn] messages remain on
        // stderr and therefore also bypass this stdout-only filter.
        return starts_with(line, "Error:") || starts_with(line, "[error]");
    }

    void flush_pending() {
        if (pending_.empty()) return;
        const bool blank = pending_ == "\n" || pending_ == "\r\n";
        if (allowed(pending_) && !(blank && last_emitted_blank_)) {
            destination_->sputn(pending_.data(),
                                static_cast<std::streamsize>(pending_.size()));
            last_emitted_blank_ = blank;
        }
        pending_.clear();
    }

    std::streambuf *destination_;
    std::string pending_;
    bool in_parameter_block_ = false;
    bool banner_started_ = false;
    int banner_separator_count_ = 0;
    bool last_emitted_blank_ = false;
    bool summary_complete_ = false;
};

bool show_parameter(const HPRLP_parameters *param, std::uint64_t bit) {
    return param->print_debug_info || (param->specified_parameter_mask & bit) != 0;
}

} // namespace

HPRLP_scoped_output_filter::HPRLP_scoped_output_filter(bool print_debug_info) {
    if (print_debug_info) return;
    original_ = std::cout.rdbuf();
    filter_.reset(new HPRLP_quiet_streambuf(original_));
    std::cout.rdbuf(filter_.get());
}

HPRLP_scoped_output_filter::~HPRLP_scoped_output_filter() {
    if (!original_) return;
    std::cout.flush();
    std::cout.rdbuf(original_);
    filter_.reset();
}

/**
 * Print HPRLP startup banner with version information
 */
void print_solver_banner() {
    std::cout << "\n";
    std::cout << "==================================================================\n";
    std::cout << "                          HPR-LP Solver                           \n";
    std::cout << "     Halpern Peaceman-Rachford Linear Programming Solver          \n";
    std::cout << "                                                                  \n";
    std::cout << "     Version: " << HPRLP_VERSION_STRING << "                       \n";
    std::cout << "  Target:  " << HPRLP_BUILD_VARIANT << " ("
              << HPRLP_CUDA_ARCHITECTURE << ")                       \n";
    std::cout << "                                                                  \n";
    std::cout << "==================================================================\n";
    std::cout << "\n";
}

/**
 * Print solver parameters
 */
void print_solver_parameters(const HPRLP_parameters *param) {
    print_solver_parameters(param, nullptr);
}

void print_solver_parameters(const HPRLP_parameters *param,
                             const char *device_description) {
    if (!param->print_debug_info && param->specified_parameter_mask == 0) return;
    std::cout << "Solver Parameters:\n";
    if (param->print_debug_info) {
        std::cout << "  Sieved Lambda:        " << (param->use_sieved_lambda ? "Enabled" : "Disabled") << "\n"
                  << "  Sieved Lambda Rho:    " << param->sieved_lambda_rho << "\n"
                  << "  Sieved Lambda Min Drop: " << param->sieved_lambda_min_drop << "\n"
                  << "  Sieved Lambda Activation Tol: " << param->sieved_lambda_activation_tol << "\n";
    }
    if (show_parameter(param, HPRLP_PARAM_DEVICE)) {
        std::cout << "  Device:              ";
        if (device_description) std::cout << device_description;
        else std::cout << "GPU " << param->device_number;
        std::cout << "\n";
    }
    if (show_parameter(param, HPRLP_PARAM_MAX_ITER)) std::cout << "  Max Iterations:      " << param->max_iter << "\n";
    if (show_parameter(param, HPRLP_PARAM_STOP_TOL)) std::cout << "  Stopping Tolerance:  " << std::scientific << std::setprecision(1) << param->stop_tol << "\n" << std::defaultfloat;
    if (show_parameter(param, HPRLP_PARAM_TIME_LIMIT)) std::cout << "  Time Limit:          " << std::fixed << std::setprecision(1) << param->time_limit << " seconds\n" << std::defaultfloat;
    if (show_parameter(param, HPRLP_PARAM_CHECK_ITER)) std::cout << "  Check Interval:      " << param->check_iter << " iterations\n";
    if (show_parameter(param, HPRLP_PARAM_CUSPARSE_SPMV)) std::cout << "  cuSPARSE SpMV:       " << (param->CUSPARSE_spmv ? "Forced" : "Auto") << "\n";
    if (show_parameter(param, HPRLP_PARAM_AUTOTUNE_VERBOSE)) std::cout << "  Autotune Verbose:    " << (param->autotune_verbose ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_SIEVED_MATRIX)) std::cout << "  Sieved Matrix:      " << (param->use_sieved_matrix ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_AUTO_MEMORY_POLICY)) std::cout << "  Auto Memory Policy:  " << (param->auto_sieved_compression_policy ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_PROGRESS_MONITOR)) std::cout << "  Progress Monitor:    " << (param->enable_progress_monitor ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_PROGRESS_CONTROL)) std::cout << "  Progress Control:    " << (param->enable_progress_control ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_PHASE2_CONTROL)) std::cout << "  Phase-2 Control:     " << (param->enable_phase2_control ? "Enabled" : "Disabled") << "\n";
    if (param->print_debug_info) std::cout << "  Sigma Rebalance:     Disabled\n";
    if (show_parameter(param, HPRLP_PARAM_RESTART_GUARD)) std::cout << "  Long Restart Guard:  " << (param->use_progress_restart_guard ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_RESTART_COOLDOWN)) std::cout << "  Restart Cooldown:    " << param->restart_cooldown_checks << " checks\n";
    if (show_parameter(param, HPRLP_PARAM_DEBUG_RESTART)) std::cout << "  Restart Debug:       " << (param->debug_restart ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_DEBUG_SIGMA)) std::cout << "  Sigma Debug:         " << (param->debug_sigma ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_FIXED_SIGMA)) {
        if (std::isfinite(param->fixed_sigma) && param->fixed_sigma > 0.0) std::cout << "  Fixed Sigma:         " << param->fixed_sigma << "\n";
        else std::cout << "  Fixed Sigma:         Adaptive\n";
    }
    const char *presolver_name = "Disabled";
    if (param->use_presolve && param->presolver != HPRLP_PRESOLVER_NONE) {
        presolver_name = param->presolver == HPRLP_PRESOLVER_GPU
            ? "GPU-Presolver"
            : "PSLP";
    }
    if (show_parameter(param, HPRLP_PARAM_PRESOLVER)) std::cout << "  Presolver:           " << presolver_name << "\n";
    if (show_parameter(param, HPRLP_PARAM_GPU_FOLDING) && param->use_presolve && param->presolver == HPRLP_PRESOLVER_GPU) {
        std::cout << "  GPU Folding:         Unavailable in vendored GPU-Presolver"
                  << " (option ignored)\n";
    }
    const bool show_scaling = param->print_debug_info ||
        (param->specified_parameter_mask & (HPRLP_PARAM_CR_SCALING |
         HPRLP_PARAM_RUIZ_SCALING | HPRLP_PARAM_POCK_SCALING |
         HPRLP_PARAM_BC_SCALING)) != 0;
    if (show_scaling) std::cout << "  Scaling:\n";
    if (show_parameter(param, HPRLP_PARAM_CR_SCALING)) std::cout << "    - Curtis-Reid:     " << (param->use_CR_scaling ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_RUIZ_SCALING)) std::cout << "    - Ruiz:            " << (param->use_Ruiz_scaling ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_POCK_SCALING)) std::cout << "    - Pock-Chambolle:  " << (param->use_Pock_Chambolle_scaling ? "Enabled" : "Disabled") << "\n";
    if (show_parameter(param, HPRLP_PARAM_BC_SCALING)) std::cout << "    - Bounds/Cost:     " << (param->use_bc_scaling ? "Enabled" : "Disabled") << "\n";
    if (param->print_debug_info) {
        std::cout << "  Debug Information:  Enabled\n";
    }
    std::cout << "\n";
}

HPRLP_solution_summary evaluate_solution_summary(
        const LP_info_cpu *model, const HPRLP_results &result) {
    HPRLP_solution_summary summary;
    if (!model || !model->A || model->m <= 0 || model->n <= 0 ||
        !model->AL || !model->AU || !model->l || !model->u || !model->c ||
        !result.x || !result.y || !result.z) {
        return summary;
    }

    std::vector<HPRLP_FLOAT> row_dual(result.y, result.y + model->m);
    std::vector<HPRLP_FLOAT> col_dual(result.z, result.z + model->n);
    project_summary_duals(model, &row_dual, &col_dual);

    std::vector<HPRLP_FLOAT> row_value(model->m, 0.0);
    std::vector<HPRLP_FLOAT> transpose_dual(model->n, 0.0);
    summary_matvec(model->A, result.x, row_value.data());
    summary_transpose_matvec(model->A, row_dual.data(),
                             transpose_dual.data());

    HPRLP_FLOAT cost_norm_squared = 0.0;
    for (int col = 0; col < model->n; ++col) {
        cost_norm_squared += model->c[col] * model->c[col];
    }
    const HPRLP_FLOAT rhs_norm =
        1.0 + std::sqrt(conceptual_rhs_norm_squared(
                  model->AL, model->AU, model->m));
    const HPRLP_FLOAT cost_norm = 1.0 + std::sqrt(cost_norm_squared);

    HPRLP_FLOAT row_violation_squared = 0.0;
    for (int row = 0; row < model->m; ++row) {
        HPRLP_FLOAT violation = 0.0;
        if (std::isfinite(model->AL[row]) &&
            row_value[row] < model->AL[row]) {
            violation = std::max(violation,
                                 model->AL[row] - row_value[row]);
        }
        if (std::isfinite(model->AU[row]) &&
            row_value[row] > model->AU[row]) {
            violation = std::max(violation,
                                 row_value[row] - model->AU[row]);
        }
        row_violation_squared += violation * violation;
    }
    HPRLP_FLOAT bound_violation_squared = 0.0;
    for (int col = 0; col < model->n; ++col) {
        HPRLP_FLOAT violation = 0.0;
        if (std::isfinite(model->l[col]) && result.x[col] < model->l[col]) {
            violation = std::max(violation, model->l[col] - result.x[col]);
        }
        if (std::isfinite(model->u[col]) && result.x[col] > model->u[col]) {
            violation = std::max(violation, result.x[col] - model->u[col]);
        }
        bound_violation_squared += violation * violation;
    }
    summary.primal_residual =
        std::max(std::sqrt(row_violation_squared),
                 std::sqrt(bound_violation_squared)) /
        rhs_norm;

    HPRLP_FLOAT dual_violation_squared = 0.0;
    for (int col = 0; col < model->n; ++col) {
        const HPRLP_FLOAT violation =
            model->c[col] - transpose_dual[col] - col_dual[col];
        dual_violation_squared += violation * violation;
    }
    summary.dual_residual = std::sqrt(dual_violation_squared) / cost_norm;

    HPRLP_FLOAT primal_linear = 0.0;
    for (int col = 0; col < model->n; ++col) {
        primal_linear += model->c[col] * result.x[col];
    }
    HPRLP_FLOAT dual_linear = 0.0;
    for (int row = 0; row < model->m; ++row) {
        const HPRLP_FLOAT support = row_dual[row] >= 0.0
            ? (std::isfinite(model->AL[row]) ? model->AL[row] : 0.0)
            : (std::isfinite(model->AU[row]) ? model->AU[row] : 0.0);
        dual_linear += row_dual[row] * support;
    }
    for (int col = 0; col < model->n; ++col) {
        const HPRLP_FLOAT support = col_dual[col] >= 0.0
            ? (std::isfinite(model->l[col]) ? model->l[col] : 0.0)
            : (std::isfinite(model->u[col]) ? model->u[col] : 0.0);
        dual_linear += col_dual[col] * support;
    }

    summary.primal_objective = primal_linear + model->obj_constant;
    summary.dual_objective = dual_linear + model->obj_constant;
    summary.objective_gap =
        std::abs(dual_linear - primal_linear) /
        (1.0 + std::abs(dual_linear) + std::abs(primal_linear));
    summary.valid =
        std::isfinite(summary.primal_objective) &&
        std::isfinite(summary.dual_objective) &&
        std::isfinite(summary.objective_gap) &&
        std::isfinite(summary.primal_residual) &&
        std::isfinite(summary.dual_residual);
    return summary;
}

/** Print the inner solution and timing summary before postsolve. */
void print_solution_summary(const HPRLP_results& result,
                            const HPRLP_solution_summary &summary) {
    const std::streamsize saved_precision = std::cout.precision();
    const std::ios::fmtflags saved_flags = std::cout.flags();

    const HPRLP_FLOAT primal_objective = summary.valid
        ? summary.primal_objective : result.primal_obj;
    const HPRLP_FLOAT dual_objective = summary.valid
        ? summary.dual_objective
        : std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    const HPRLP_FLOAT objective_gap = summary.valid
        ? summary.objective_gap : result.gap;
    const HPRLP_FLOAT primal_residual = summary.valid
        ? summary.primal_residual : result.residuals;
    const HPRLP_FLOAT dual_residual = summary.valid
        ? summary.dual_residual : result.residuals;

    std::cout << "\n=== Solution Summary ===\n"
              << "Status: " << result.status << "\n"
              << "Iterations: " << result.iter << "\n"
              << std::fixed << std::setprecision(8)
              << "Primal Objective: " << primal_objective << "\n"
              << "Dual Objective: " << dual_objective << "\n"
              << std::scientific << std::setprecision(2)
              << "Objective Gap: " << objective_gap << "\n"
              << "Primal Residual: " << primal_residual << "\n"
              << "Dual Residual: " << dual_residual << "\n"
              << std::fixed << std::setprecision(2)
              << "Total Time: " << result.timing.total_time << " seconds\n";
    // Detailed timing and sieved-state statistics are retained verbatim in
    // debug mode; the quiet stream filter removes these lines otherwise.
    std::cout << std::fixed << std::setprecision(5)
              << "Presolve Time: " << result.timing.presolve_time << " seconds\n"
              << "Setup Time: " << result.timing.setup_time << " seconds\n"
              << "Scaling Time: " << result.timing.scaling_time << " seconds\n"
              << "Analyze Time: " << result.timing.analyze_time << " seconds\n"
              << "Power Time: " << result.timing.power_iteration_time << " seconds\n"
              << "Solve Time: " << result.timing.solve_time << " seconds\n"
              << "Folding Time: " << result.folding_time << " seconds\n"
              << "Interior Percentage: " << result.interior_percentage << "%\n"
              << "Sieved Activation Checks: " << result.sieved_activation_checks << "\n"
              << "Sieved Active Iterations: " << result.sieved_active_iterations << "\n"
              << "Sieved First Iteration: " << result.sieved_first_iteration << "\n"
              << "Sieved Rebuilds: " << result.sieved_rebuilds << "\n"
              << "Sieved Build Time: " << result.sieved_build_time << " seconds\n"
              << "Sieved Last Trigger Iteration: " << result.sieved_last_trigger_iteration << "\n"
              << "Sieved Last Free Ratio: " << result.sieved_last_free_ratio << "\n"
              << "Sieved Last Trigger Residual: " << result.sieved_last_trigger_residual << "\n"
              << "Sieved Last Trigger Sigma: " << result.sieved_last_trigger_sigma << "\n"
              << "Sieved Last Free Columns: " << result.sieved_last_free_columns << "\n"
              << "Sieved Active Iteration Ratio: " << result.sieved_active_iteration_ratio << "\n"
              << "Sieved Average Column Ratio: " << result.sieved_average_column_ratio << "\n"
              << "Sieved Average NNZ Ratio: " << result.sieved_average_nnz_ratio << "\n"
              << "Sieved Minimum Column Ratio: " << result.sieved_minimum_column_ratio << "\n"
              << "Sieved Minimum NNZ Ratio: " << result.sieved_minimum_nnz_ratio << "\n"
              << "Sieved Lambda Valid: " << (result.sieved_lambda_valid ? "true" : "false") << "\n"
              << std::scientific << std::setprecision(8)
              << "Sieved Lambda: " << result.sieved_lambda << "\n"
              << "Sieved Lambda Estimates: " << result.sieved_lambda_estimates << "\n"
              << "Sieved Lambda Power Iterations: " << result.sieved_lambda_iterations << "\n"
              << "Iteration Lambda: " << result.iteration_lambda << "\n"
              << "Sieved Lambda Engaged: " << (result.sieved_lambda_engaged ? "true" : "false") << "\n"
              << "Sieved Lambda Activations: " << result.sieved_lambda_activations << "\n"
              << "Sieved Lambda Retries: " << result.sieved_lambda_retries << "\n"
              << "Sieved Lambda Time: " << result.sieved_lambda_time << " seconds\n\n"
              << std::flush;

    std::cout.flags(saved_flags);
    std::cout.precision(saved_precision);
}

static HPRLP_finite_abs_range finite_abs_range(const HPRLP_FLOAT* values,
                                       std::size_t count) {
    HPRLP_finite_abs_range range;
    if (!values) {
        return range;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (std::isinf(values[i])) {
            if (std::signbit(values[i])) {
                range.has_negative_infinity = true;
            } else {
                range.has_positive_infinity = true;
            }
            continue;
        }
        if (!std::isfinite(values[i])) {
            continue;
        }
        const HPRLP_FLOAT magnitude = std::abs(values[i]);
        range.minimum = std::min(range.minimum, magnitude);
        range.maximum = std::max(range.maximum, magnitude);
        range.has_value = true;
    }
    return range;
}

static void print_finite_abs_range(const char* name,
                                   const HPRLP_finite_abs_range& range) {
    std::cout << "  " << std::left << std::setw(3) << name << std::right << " ";
    if (!range.has_value) {
        if (range.has_negative_infinity && range.has_positive_infinity) {
            std::cout << "[-Inf, Inf]\n";
        } else if (range.has_negative_infinity) {
            std::cout << "[-Inf, -Inf]\n";
        } else if (range.has_positive_infinity) {
            std::cout << "[Inf, Inf]\n";
        } else {
            std::cout << "[n/a, n/a]\n";
        }
        return;
    }
    std::cout << "[" << range.minimum << ", " << range.maximum << "]\n";
}

void print_numerical_ranges(const HPRLP_numerical_ranges &ranges,
                            const char *stage) {
    const std::streamsize saved_precision = std::cout.precision();
    const std::ios::fmtflags saved_flags = std::cout.flags();

    std::cout << "\nNumerical ranges " << stage
              << " (finite absolute values):\n"
              << std::scientific << std::setprecision(2);
    print_finite_abs_range("A", ranges.A);
    print_finite_abs_range("AL", ranges.AL);
    print_finite_abs_range("AU", ranges.AU);
    print_finite_abs_range("l", ranges.l);
    print_finite_abs_range("u", ranges.u);
    print_finite_abs_range("c", ranges.c);
    std::cout.flags(saved_flags);
    std::cout.precision(saved_precision);
    std::cout << std::flush;
}

void print_numerical_ranges(const LP_info_cpu *model, const char *stage) {
    if (!model || !model->A) {
        const std::streamsize saved_precision = std::cout.precision();
        const std::ios::fmtflags saved_flags = std::cout.flags();
        std::cout << "\nNumerical ranges " << stage
                  << " (finite absolute values):\n"
                  << "  unavailable\n";
        std::cout.flags(saved_flags);
        std::cout.precision(saved_precision);
        std::cout << std::flush;
        return;
    }

    HPRLP_numerical_ranges ranges;
    ranges.A = finite_abs_range(
        model->A->value,
        static_cast<std::size_t>(model->A->numElements));
    ranges.AL = finite_abs_range(
        model->AL, static_cast<std::size_t>(model->m));
    ranges.AU = finite_abs_range(
        model->AU, static_cast<std::size_t>(model->m));
    ranges.l = finite_abs_range(
        model->l, static_cast<std::size_t>(model->n));
    ranges.u = finite_abs_range(
        model->u, static_cast<std::size_t>(model->n));
    ranges.c = finite_abs_range(
        model->c, static_cast<std::size_t>(model->n));
    print_numerical_ranges(ranges, stage);
}
