#include <cstdlib>
// Cross-engine state handoff tests. The CPU recurrence uses dense long-double
// products and independently selected sets; it never consumes GPU masks.
// Direction changes use the real restart operation, never a storage rebuild.
#include "../../../src/lp/state/solver.hpp"
#include "../../../src/lp/state/preprocessing/preprocess.h"
#include "../../../src/lp/hpr/graph/graph_batch_policy.h"
#include "../../../src/lp/hpr/graph/solver_cuda_graph.h"
#include "../../../src/lp/hpr/iteration/main_iterate.h"
#include "../../../src/lp/hpr/sieving/col_sieving.cuh"
#include "../../../src/lp/hpr/sieving/row_sieving.cuh"
#include "../../../src/lp/scaling/scaling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Real = long double;
using Vec = std::vector<Real>;
enum class Mode { Columns, Rows };

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
void close(double actual, Real expected, const std::string &label,
           Real tolerance = 3e-10L) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(Real(actual) - expected) > tolerance * (1 + std::abs(expected))) {
        std::ostringstream out;
        out.precision(18);
        out << label << ": actual=" << actual << " expected=" << expected;
        throw std::runtime_error(out.str());
    }
}
template <class T> std::vector<T> download(const T *source, int count) {
    require(source || count == 0, "download from absent state");
    std::vector<T> values(count);
    if (count) CUDA_CHECK(cudaMemcpy(values.data(), source, sizeof(T) * count,
                                    cudaMemcpyDeviceToHost));
    return values;
}
void upload(double *target, const Vec &values, cudaStream_t stream) {
    const std::vector<double> copy(values.begin(), values.end());
    if (!copy.empty()) CUDA_CHECK(cudaMemcpyAsync(target, copy.data(),
        copy.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
void compare(const double *actual, const Vec &expected, const std::string &label) {
    const auto values = download(actual, static_cast<int>(expected.size()));
    for (std::size_t i = 0; i < expected.size(); ++i)
        close(values[i], expected[i], label + "[" + std::to_string(i) + "]");
}
Real project(Real value, Real lower, Real upper) {
    return std::min(upper, std::max(lower, value));
}

struct Problem {
    int m = 12, n = 16;
    std::vector<double> a, lower, upper, cost, row_lower, row_upper;
    Vec x0, y0;
    double sigma = 0.03125, global = 64;
    Problem() : a(m * n, 0), lower(n, 0), upper(n, 4), cost(n, 1000),
        row_lower(m, -1000000), row_upper(m, 1000000), x0(n, 0), y0(m, 0) {
        // Free columns 0,1 are a rank-one operator with exact spectrum 2.
        // Other columns stay at lower/upper anchors, including nonzero bounds.
        a[0] = a[1] = 1;
        cost[0] = cost[1] = 0;
        x0[0] = 0.25; x0[1] = 0.5;
        lower[2] = 1; x0[2] = 1;
        upper[3] = 2; x0[3] = 2; cost[3] = -1000;
        for (int j = 2; j < n; ++j)
            a[(1 + (j - 2) % (m - 1)) * n + j] = j == 2 ? 4 : 0.5;
        row_lower[0] = row_upper[0] = 1;
        y0[0] = 0.125; y0[1] = 0.0625;
    }
};

struct Oracle {
    const Problem &p;
    Vec x, y, x0, y0, xbar, ybar, xhat, zbar, yobj;
    Vec projected_x, projected_y, projected_z, projected_yobj;
    std::vector<std::uint8_t> fixed, cached_fixed, retained, cached_rows;
    bool column_cache = false, row_cache = false, row_disabled = false;
    int k = 0;
    Mode mode = Mode::Columns;
    double sigma, lambda;

    explicit Oracle(const Problem &problem) : p(problem), x(p.x0), y(p.y0),
        x0(x), y0(y), xbar(x), ybar(y), xhat(x), zbar(p.n), yobj(p.m),
        projected_x(p.n), projected_y(p.m), projected_z(p.n), projected_yobj(p.m),
        fixed(p.n), cached_fixed(p.n), retained(p.m, 1), cached_rows(p.m, 1),
        sigma(p.sigma), lambda(p.global) {}

    long long nnz(const std::vector<std::uint8_t> &selected, bool rows) const {
        long long count = 0;
        for (int i = 0; i < p.m; ++i) for (int j = 0; j < p.n; ++j)
            if (p.a[i * p.n + j] != 0 && selected[rows ? i : j]) ++count;
        return count;
    }
    void primal(bool normal) {
        for (int j = 0; j < p.n; ++j) {
            Real direction = -Real(p.cost[j]);
            for (int i = 0; i < p.m; ++i)
                direction += Real(p.a[i * p.n + j]) * y[i];
            projected_x[j] = mode == Mode::Columns && !normal && fixed[j]
                ? x0[j] : project(x[j] + sigma * direction, p.lower[j], p.upper[j]);
            projected_z[j] = (projected_x[j] - x[j]) / sigma - direction;
            xhat[j] = 2 * projected_x[j] - x[j];
        }
        if (normal && mode == Mode::Columns) {
            std::vector<std::uint8_t> candidate(p.n);
            for (int j = 0; j < p.n; ++j) {
                const bool bound = (std::isfinite(p.lower[j]) && x0[j] == p.lower[j]) ||
                                   (std::isfinite(p.upper[j]) && x0[j] == p.upper[j]);
                candidate[j] = bound && projected_x[j] == x0[j] && (k == 0 || fixed[j]);
            }
            if (k == 0 && column_cache) {
                auto conservative = candidate;
                for (int j = 0; j < p.n; ++j) conservative[j] &= cached_fixed[j];
                const auto saved = nnz(candidate, false) - nnz(conservative, false);
                std::vector<std::uint8_t> all(p.n, 1);
                const auto kept = nnz(all, false) - nnz(conservative, false);
                if (!(saved > 0 && 5 * saved >= 2 * kept)) candidate = conservative;
            }
            fixed = candidate;
        }
    }
    void select_rows() {
        if (!row_disabled) {
            std::vector<std::uint8_t> required(p.m);
            for (int i = 0; i < p.m; ++i) {
                Real v = 0;
                for (int j = 0; j < p.n; ++j) v += Real(p.a[i * p.n + j]) * xhat[j];
                required[i] = v < p.row_lower[i] || v > p.row_upper[i] ||
                    y0[i] != 0 || (k != 0 && retained[i]);
            }
            auto admitted = [&](const std::vector<std::uint8_t> &support) {
                return 2 * std::count(support.begin(), support.end(), std::uint8_t(1)) < p.m;
            };
            if (k == 0 && row_cache) {
                auto conservative = required;
                for (int i = 0; i < p.m; ++i) conservative[i] |= cached_rows[i];
                const auto kept = nnz(conservative, true);
                const auto saved = kept - nnz(required, true);
                if (!(saved > 0 && 5 * saved >= 2 * kept) &&
                    (admitted(conservative) || !admitted(required))) required = conservative;
            }
            retained = required;
            if (!admitted(retained)) { std::fill(retained.begin(), retained.end(), 1); row_disabled = true; }
            else { cached_rows = retained; row_cache = true; }
        }
    }
    double row_spectrum() const {
        // Every retained fixture row has disjoint columns. Its nonzero
        // singular values are the row norms, which gives an exact oracle.
        Real largest = 0;
        for (int i = 0; i < p.m; ++i) if (retained[i]) {
            Real norm = 0;
            for (int j = 0; j < p.n; ++j)
                norm += Real(p.a[i * p.n + j]) * p.a[i * p.n + j];
            largest = std::max(largest, norm);
            for (int k = 0; k < i; ++k) if (retained[k]) {
                Real dot = 0;
                for (int j = 0; j < p.n; ++j)
                    dot += Real(p.a[i * p.n + j]) * p.a[k * p.n + j];
                require(dot == 0, "row spectrum oracle lost disjoint support");
            }
        }
        return double(largest);
    }
    void finish(bool normal) {
        const Real product = Real(sigma) * lambda;
        for (int i = 0; i < p.m; ++i) {
            Real argument = -product * y[i];
            for (int j = 0; j < p.n; ++j)
                argument += Real(p.a[i * p.n + j]) * xhat[j];
            projected_yobj[i] = project(argument, p.row_lower[i], p.row_upper[i]);
            projected_y[i] = mode == Mode::Rows && !normal && !retained[i]
                ? 0 : (projected_yobj[i] - argument) / product;
        }
        const Real alpha = Real(1) / (k + 2), beta = Real(k + 1) / (k + 2);
        for (int j = 0; j < p.n; ++j) x[j] = alpha * x0[j] + beta * xhat[j];
        for (int i = 0; i < p.m; ++i) y[i] = alpha * y0[i] + beta * (2 * projected_y[i] - y[i]);
        if (normal) {
            xbar = projected_x; ybar = projected_y; zbar = projected_z; yobj = projected_yobj;
        }
        ++k;
    }
    void restart(Mode next, double new_sigma) {
        x = x0 = xbar; y = y0 = ybar;
        mode = next; sigma = new_sigma; lambda = p.global; k = 0;
        row_disabled = false;
        std::fill(fixed.begin(), fixed.end(), 0);
        std::fill(retained.begin(), retained.end(), 1);
    }
};

struct Fixture {
    Problem p;
    LP_info_cpu *host = nullptr;
    LP_info_gpu lp{};
    Scaling_info scale{};
    HPRLP_workspace_gpu ws{};
    HPRLP_parameters parameters{};
    HPRLP_row_sieving_state *rows = nullptr;
    Oracle oracle;
    int total = 0;
    bool column_dirty = false;

    Fixture(bool sieved_lambda_enabled, double rho) : oracle(p) {
        std::vector<std::int64_t> offsets{0};
        std::vector<int> columns;
        std::vector<double> values;
        for (int i = 0; i < p.m; ++i) {
            for (int j = 0; j < p.n; ++j) if (p.a[i * p.n + j] != 0) {
                columns.push_back(j); values.push_back(p.a[i * p.n + j]);
            }
            offsets.push_back(values.size());
        }
        host = create_model_from_arrays64(p.m, p.n, values.size(), offsets.data(),
            columns.data(), values.data(), p.row_lower.data(), p.row_upper.data(),
            p.lower.data(), p.upper.data(), p.cost.data(), false);
        require(host && host->m == p.m && host->n == p.n, "fixture dimensions changed");
        copy_lpinfo_to_device(host, &lp);
        ws.m = p.m; ws.n = p.n;
        allocate_memory(&ws, &lp);
        parameters.CUSPARSE_spmv = true;
        parameters.use_presolve = false;
        parameters.use_sieved_matrix = true;
        parameters.use_sieved_lambda = sieved_lambda_enabled;
        parameters.sieved_lambda_rho = rho;
        parameters.use_CR_scaling = parameters.use_Ruiz_scaling = false;
        parameters.use_Pock_Chambolle_scaling = parameters.use_bc_scaling = false;
        scaling(&lp, &scale, &parameters, ws.cublasHandle);
        analyze_spmv_pattern(&ws, &parameters);
        ws.sieved_backend_autotune_done = true;
        hprlp_initialize_sieved_matrix_state(&ws);
        upload(ws.x, p.x0, ws.stream); upload(ws.last_x, p.x0, ws.stream);
        upload(ws.x_bar, p.x0, ws.stream); upload(ws.x_hat, p.x0, ws.stream);
        upload(ws.y, p.y0, ws.stream); upload(ws.last_y, p.y0, ws.stream);
        upload(ws.y_bar, p.y0, ws.stream);
        ws.sigma = p.sigma; ws.lambda_max = ws.iteration_lambda = p.global;
        reset_halpern_runtime_params(&ws);
        rows = hprlp_create_row_sieving(&ws);
        require(rows != nullptr, "row workspace allocation failed");
        hprlp_prepare_sieving_epoch(&ws);
    }
    ~Fixture() noexcept {
        if (ws.stream) {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(ws.stream, &capture) == cudaSuccess &&
                capture != cudaStreamCaptureStatusNone) {
                cudaGraph_t discarded = nullptr;
                (void)cudaStreamEndCapture(ws.stream, &discarded);
                if (discarded) (void)cudaGraphDestroy(discarded);
            }
            (void)cudaStreamSynchronize(ws.stream);
        }
        auto cleanup = [](auto action) noexcept { try { action(); } catch (...) {} };
        cleanup([&] { hprlp_destroy_row_sieving(rows, &ws); });
        cleanup([&] { hprlp_free_sieved_matrix_state(&ws); });
        cleanup([&] { free_workspace(&ws); });
        cleanup([&] { free_scaling_info(&scale); });
        cleanup([&] { free_lp_info(&lp); });
        cleanup([&] { if (host) free_model(host); });
    }
    HPRLP_residuals admission() const {
        // Explicit fixture-only admission. These zero values are not claimed
        // to be measured residuals or a convergence certificate.
        HPRLP_residuals r{};
        r.is_updated = true; r.KKTx_and_gap_org_bar = 0;
        r.err_Rp_org_bar = r.err_Rd_org_bar = r.rel_gap_bar = 0;
        return r;
    }
    void flush_columns() {
        hprlp_flush_sieved_matrix_state(&ws);
        column_dirty = false;
    }
    void check_state(const std::string &label, bool materialized = true) {
        CUDA_CHECK(cudaStreamSynchronize(ws.stream));
        require(!column_dirty, label + " needs a canonical-state flush");
        compare(ws.x, oracle.x, label + " x"); compare(ws.y, oracle.y, label + " y");
        compare(ws.last_x, oracle.x0, label + " anchor_x");
        compare(ws.last_y, oracle.y0, label + " anchor_y");
        require(download(ws.halpern_inner, 1)[0] == oracle.k, label + " Halpern count");
        auto factors = download(ws.halpern_factors, 2);
        close(factors[0], Real(1) / (oracle.k + 2), label + " anchor weight");
        close(factors[1], Real(oracle.k + 1) / (oracle.k + 2), label + " iterate weight");
        close(ws.iteration_lambda, oracle.lambda, label + " metric");
        auto params = download(ws.Halpern_params, 4);
        close(params[0], oracle.sigma, label + " sigma");
        close(params[1], Real(oracle.sigma) * oracle.lambda, label + " sigma*lambda");
        if (materialized) {
            compare(ws.x_bar, oracle.xbar, label + " normal xbar");
            compare(ws.y_bar, oracle.ybar, label + " normal ybar");
            compare(ws.z_bar, oracle.zbar, label + " normal zbar");
        }
        if (oracle.mode == Mode::Rows) {
            require(!hprlp_sieved_matrix_active(&ws) && !hprlp_sieving_has_fixed(&ws),
                    label + " dormant column state still active");
            HPRLP_sieved_column_view view{};
            require(!hprlp_get_sieved_column_view(&ws, &view), label + " stale sieved view");
            require(ws.sieved_lambda_engaged == (oracle.lambda < p.global),
                    label + " row map metric flag differs from its current operator");
            for (int i = 0; i < p.m; ++i) if (!oracle.retained[i]) {
                const auto current = download(ws.y, p.m);
                require(current[i] == 0 && oracle.y0[i] == 0, label + " row zero invariant");
            }
        }
    }
    void check_column_mask() {
        const auto mask = download(hprlp_sieving_mask(&ws), p.n);
        for (int j = 0; j < p.n; ++j)
            require((mask[j] != HPRLP_XBAR_INTERIOR) == bool(oracle.fixed[j]),
                    "column mask differs from independent intersection");
    }
    void normal(bool build_columns = true) {
        const bool first = oracle.k == 0;
        const int departure = oracle.k;
        if (oracle.mode == Mode::Columns) flush_columns();
        oracle.primal(true);
        if (oracle.mode == Mode::Columns) {
            update_zx_check_gpu(&ws);
            const bool changed = first ? (hprlp_sieving_finish_epoch_after_x(&ws), true)
                                       : hprlp_sieving_after_normal_x(&ws);
            if (!first) hprlp_sieving_prepare_normal_operator(&ws);
            check_column_mask();
            auto residual = admission();
            if (build_columns) {
                hprlp_update_sieved_matrix_mode(&ws, &lp, &scale, &parameters,
                                                &residual, total, true, false);
                require(hprlp_sieved_matrix_active(&ws), "fixture failed column admission");
                oracle.cached_fixed = oracle.fixed; oracle.column_cache = true;
            }
            const double previous = ws.iteration_lambda;
            if (first || changed)
                require(hprlp_update_epoch_sieved_lambda(&ws, &parameters, &residual, total, first),
                        "column metric update failed");
            const bool sieved_expected = build_columns && parameters.use_sieved_lambda &&
                                       parameters.sieved_lambda_rho > 0;
            require(ws.sieved_lambda_engaged == sieved_expected, "unexpected sieved metric engagement");
            // Only columns 0,1 can be free in this fixture, and both have a
            // unit coefficient in row 0: ||B||^2 = 2, independently of plans.
            require(!oracle.fixed[0] && !oracle.fixed[1] &&
                std::count(oracle.fixed.begin(), oracle.fixed.end(), std::uint8_t(0)) == 2,
                "rank-one metric fixture changed its free set");
            const double expected = sieved_expected
                ? (1 - parameters.sieved_lambda_rho) * p.global + parameters.sieved_lambda_rho * 2.02
                : p.global;
            close(ws.iteration_lambda, expected, "rank-one numerical metric");
            require(first || ws.iteration_lambda >= previous, "column metric decreased mid-epoch");
            oracle.lambda = expected;
            upload_halpern_iter_params_if_needed(&ws);
            update_y_check_gpu(&ws);
            advance_halpern_factors(&ws);
            hprlp_sync_sieved_matrix_state_from_full(&ws);
        } else {
            const auto old_support = oracle.retained;
            const double old_lambda = oracle.lambda;
            oracle.select_rows();
            const bool use_local = parameters.use_sieved_lambda &&
                parameters.sieved_lambda_rho > 0 && !oracle.row_disabled;
            const double raw = oracle.row_spectrum();
            require(!use_local || raw <= .7 * p.global, "row metric fixture exceeds entry cutoff");
            const double selected = use_local
                ? (1 - parameters.sieved_lambda_rho) * p.global +
                    parameters.sieved_lambda_rho * std::min(p.global, 1.01 * raw)
                : p.global;
            oracle.lambda = first ? selected : std::max(old_lambda, selected);
            if (!first && old_support == oracle.retained)
                require(oracle.lambda == old_lambda, "same-R oracle metric changed");
            update_zx_check_gpu(&ws);
            compute_y_check_product_gpu(&ws);
            auto residual = admission();
            hprlp_row_sieving_before_normal_y(rows, &ws, &parameters, &residual, departure);
            close(ws.iteration_lambda, oracle.lambda, "row same-normal pre-Y metric");
            upload_halpern_iter_params_if_needed(&ws);
            update_y_check_from_product_gpu(&ws);
            advance_halpern_factors(&ws);
            hprlp_row_sieving_finish_normal(rows, &ws);
        }
        oracle.finish(true); ++total;
        if (oracle.mode == Mode::Rows) {
            const auto view = hprlp_get_row_sieving_view(rows);
            require(view.active == !oracle.row_disabled, "row admission differs from oracle");
            require(download(view.retained_mask, p.m) == oracle.retained,
                    "row nested set differs from independent intersection");
        }
        check_state("normal k=" + std::to_string(departure));
    }
    void lazy(int count, bool flush = true) {
        require(oracle.k > 0, "lazy k0 is forbidden");
        const auto old_xbar = download(ws.x_bar, p.n), old_ybar = download(ws.y_bar, p.m);
        const auto old_zbar = download(ws.z_bar, p.n);
        int actual = 0;
        if (oracle.mode == Mode::Columns) {
            // The column launcher accepts a single pair or exactly one graph
            // batch. The row launcher itself handles arbitrary pair counts.
            while (actual < count) {
                const int request = count - actual >= HPRLP_NORMAL_GRAPH_BATCH_SIZE
                    ? HPRLP_NORMAL_GRAPH_BATCH_SIZE : 1;
                const int advanced = hprlp_launch_sieved_matrix_iterations(
                    &ws, total + actual, 0, request);
                require(advanced == request, "column graph did not honor its supported batch size");
                actual += advanced;
            }
        } else actual = hprlp_launch_row_sieving(rows, &ws, count);
        require(actual == count, "graph advance count differs from request");
        for (int i = 0; i < count; ++i) { oracle.primal(false); oracle.finish(false); ++total; }
        column_dirty = oracle.mode == Mode::Columns;
        if (oracle.mode == Mode::Columns && flush) flush_columns();
        if (oracle.mode == Mode::Rows) {
            require(download(ws.x_bar, p.n) == old_xbar && download(ws.y_bar, p.m) == old_ybar &&
                    download(ws.z_bar, p.n) == old_zbar, "row map corrupted normal outputs");
        }
        if (!column_dirty) check_state("lazy", oracle.mode == Mode::Rows);
    }
    void restart(Mode next) {
        require(!column_dirty, "restart must flush before installing a new anchor");
        // Tests call this after a materialized normal pair.
        const Vec new_x = oracle.xbar, new_y = oracle.ybar;
        if (oracle.mode == Mode::Columns) flush_columns();
        HPRLP_restart restart{}; restart.restart_flag = 1;
        ws.sigma *= 0.75;
        do_restart(&ws, &restart);
        hprlp_restart_sieved_lambda_epoch(&ws, total);
        hprlp_suspend_sieving_epoch(&ws);
        hprlp_reset_row_sieving(rows, &ws);
        if (next == Mode::Columns) hprlp_prepare_sieving_epoch(&ws);
        upload_halpern_iter_params_if_needed(&ws);
        upload_halpern_restart_params(&ws, &restart);
        oracle.restart(next, ws.sigma);
        require(!hprlp_sieved_matrix_active(&ws) && !hprlp_row_sieving_active(rows),
                "restart exposed an old sieved map before k0");
        require(!ws.graph_initialized, "old full graph survived direction change");
        compare(ws.x, new_x, "restart x checkpoint"); compare(ws.y, new_y, "restart y checkpoint");
        check_state("restart", false);
        // Dormant APIs must not overwrite the new anchor from old sieved data.
        const auto x = download(ws.x, p.n), y = download(ws.y, p.m);
        hprlp_flush_sieved_matrix_state(&ws);
        hprlp_sync_sieved_matrix_state_from_full(&ws);
        require(download(ws.x, p.n) == x && download(ws.y, p.m) == y,
                "dormant column cache overwrote restart state");
    }
};

void test_cross_engine(bool sieved_lambda_enabled, double rho) {
    Fixture f(sieved_lambda_enabled, rho);
    f.normal();
    f.lazy(HPRLP_NORMAL_GRAPH_BATCH_SIZE + 1, false);
    require(f.column_dirty, "dirty sieved handoff was not exercised");
    f.flush_columns(); f.check_state("flushed column", false);
    f.normal(); f.restart(Mode::Rows); f.normal();
    const auto first_row = hprlp_get_row_sieving_view(f.rows);
    require(first_row.active && first_row.retained_rows < f.p.m,
            "row sieved path was not exercised");
    f.lazy(HPRLP_NORMAL_GRAPH_BATCH_SIZE + 2); f.normal();
    const auto cached_row = hprlp_get_row_sieving_view(f.rows);
    f.restart(Mode::Columns); f.normal(); f.lazy(3); f.normal();
    f.restart(Mode::Rows); f.normal(); f.lazy(HPRLP_NORMAL_GRAPH_BATCH_SIZE + 1); f.normal();
    const auto reused_row = hprlp_get_row_sieving_view(f.rows);
    require(reused_row.rebuilds == cached_row.rebuilds &&
            reused_row.appends == cached_row.appends &&
            reused_row.graph_captures == cached_row.graph_captures,
            "same row support failed to reuse storage/graphs across a column epoch");

    HPRLP_results before{}; before.iter = f.total;
    hprlp_collect_sieved_matrix_results(&f.ws, &before);
    const auto sieved_estimates = before.sieved_lambda_estimates;
    const auto before_active = before.sieved_active_iterations;
    const auto before_builds = before.sieved_rebuilds;
    const auto before_time = before.sieved_build_time;
    const auto before_lambda = before.iteration_lambda;
    hprlp_accumulate_row_sieving_results(f.rows, &f.ws, &before);
    require(before.sieved_lambda_estimates == sieved_estimates + reused_row.lambda_estimates,
            "row result accumulation lost or duplicated spectral history");
    close(before.iteration_lambda, f.ws.iteration_lambda, "combined final row metric");
    (void)before_lambda;
    require(before.sieved_active_iterations == before_active + reused_row.sieved_updates &&
            before.sieved_rebuilds == before_builds + reused_row.rebuilds,
            "row and column work counters did not accumulate");
    close(before.sieved_build_time, before_time + reused_row.build_seconds, "combined build time");
    require((sieved_estimates > 0) == (sieved_lambda_enabled && rho > 0),
            "sieved OFF/rho0 unexpectedly estimated a spectrum");
    std::cout << "PASS Columns->Rows->Columns->Rows sieved=" << sieved_lambda_enabled
              << " rho=" << rho << " dense/state/metric/cache/counters\n";
}

void test_direct_graph_capacity_fallback() {
    Fixture f(false,0.95);
    f.normal(false);
    // A completed failed allocation attempt leaves initialized=true and no
    // executable. Exercise both real fallback dispatches against the dense
    // long-double recurrence, including check bars and exact pair counts.
    f.ws.graph_initialized=true;
    f.ws.check_graph_initialized=true;
    for(int i=0;i<12;++i) {
        const bool normal=(i%3)==0;
        f.oracle.primal(normal);
        if(normal) launch_check_cuda_graph(&f.ws);
        else require(launch_normal_cuda_graph_or_direct(&f.ws,true)==1,
                     "direct fallback advanced a nonexistent graph batch");
        f.oracle.finish(normal);++f.total;
        f.check_state("direct graph capacity fallback",normal);
    }
    std::cout<<"PASS direct GPU normal/check graph fallback dense oracle and pair counts\n";
}

void test_retire_captured_column_full_graph() {
    // A deliberate current-state perturbation is a callback sentinel, not a
    // natural solve trajectory. Prove first that the old captured callback
    // observes it and releases the formerly fixed column. This makes the
    // later unchanged-mask assertion a dynamic stale-callback check.
    {
        Fixture control(false, 0.95);
        control.normal(false);
        rebuild_cuda_graph(&control.ws);
        control.oracle.x[2] = 3;
        upload(control.ws.x, control.oracle.x, control.ws.stream);
        CUDA_CHECK(cudaGraphLaunch(control.ws.graph_exec, control.ws.stream));
        CUDA_CHECK(cudaStreamSynchronize(control.ws.stream));
        require(download(hprlp_sieving_mask(&control.ws), control.p.n)[2] ==
                    HPRLP_XBAR_INTERIOR,
                "stale-callback sentinel failed to release the control mask");
    }
    Fixture f(false, 0.95);
    f.normal(false);
    require(hprlp_sieving_full_graph_allowed(&f.ws), "fixture did not allow fast full capture");
    const auto *const old_mask_pointer = hprlp_sieving_mask(&f.ws);
    const auto old_mask = download(old_mask_pointer, f.p.n);
    require(old_mask[2] != HPRLP_XBAR_INTERIOR && old_mask[3] != HPRLP_XBAR_INTERIOR,
            "nonzero-anchor mask hook not armed for stale graph test");
    rebuild_cuda_graph(&f.ws); // Captures the old column after-fast-X mask hook.
    require(f.ws.graph_initialized, "full graph was not captured");
    f.restart(Mode::Rows); f.normal();
    hprlp_disable_row_sieving_for_epoch(f.rows, &f.ws);
    f.oracle.row_disabled = true;
    std::fill(f.oracle.retained.begin(), f.oracle.retained.end(), 1);
    require(!hprlp_row_sieving_active(f.rows), "row disable did not restore full mode");
    require(!f.ws.graph_initialized, "direction transition failed to invalidate full graph");
    f.oracle.x[2] = 3;
    upload(f.ws.x, f.oracle.x, f.ws.stream);
    rebuild_cuda_graph(&f.ws);
    CUDA_CHECK(cudaGraphLaunch(f.ws.graph_exec_batch, f.ws.stream));
    for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
        f.oracle.primal(false); f.oracle.finish(false); ++f.total;
    }
    f.check_state("row full fallback", false);
    require(download(old_mask_pointer, f.p.n) == old_mask,
            "stale column mask kernel was still captured in row full graph");
    f.normal();
    require(!hprlp_row_sieving_active(f.rows), "ordinary normal re-enabled disabled row epoch");
    std::cout << "PASS retired column full graph, dormant mask, and row D-empty fallback\n";
}
} // namespace

int main(int argc, char **argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    CUDA_CHECK(cudaSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    try {
        test_cross_engine(true, 0.95);
        test_cross_engine(false, 0.95);
        test_cross_engine(true, 0.0);
        test_direct_graph_capacity_fallback();
        test_retire_captured_column_full_graph();
        std::cout << "row/column epoch handoff dense-oracle tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "row/column epoch handoff failure: " << error.what() << '\n';
        return 1;
    }
}
