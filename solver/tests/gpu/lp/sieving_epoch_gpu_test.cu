// Algorithm 3.1 within restart epochs.  The reference below is dense CPU
// arithmetic and does not call solver projection, mask, or iteration helpers.
#include "../../../src/lp/state/solver.hpp"
#include "../../../src/lp/state/preprocessing/preprocess.h"
#include "../../../src/lp/hpr/iteration/main_iterate.h"
#include "../../../src/lp/hpr/graph/solver_cuda_graph.h"
#include "../../../src/lp/hpr/graph/graph_batch_policy.h"
#include "../../../src/lp/hpr/sieving/sieved_lambda.cuh"
#include "../../../src/lp/hpr/sieving/pair_observation.cuh"
#include "../../../src/lp/hpr/sieving/col_sieving.cuh"
#include "../../../src/lp/scaling/scaling.h"
#include "../../../src/lp/hpr/sieving/sieving_metric.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Real = long double;
using Vec = std::vector<Real>;
constexpr double inf = std::numeric_limits<double>::infinity();

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
void close(double actual, Real expected, const std::string &where,
           Real tolerance = 3e-10L) {
    // Explicit finiteness checks are essential: abs(NaN) > tolerance is false.
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(Real(actual) - expected) >
            tolerance * (1 + std::abs(expected))) {
        std::ostringstream out;
        out.precision(18);
        out << where << ": actual=" << actual << " expected=" << expected;
        throw std::runtime_error(out.str());
    }
}
template <class T> std::vector<T> download(const T *p, int count) {
    std::vector<T> result(count);
    if (count) CUDA_CHECK(cudaMemcpy(result.data(), p, count * sizeof(T),
                                    cudaMemcpyDeviceToHost));
    return result;
}
void upload(double *p, const Vec &v, cudaStream_t stream) {
    std::vector<double> values(v.begin(), v.end());
    CUDA_CHECK(cudaMemcpyAsync(p, values.data(), values.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
void compare(const double *p, const Vec &expected, const std::string &where) {
    auto actual = download(p, static_cast<int>(expected.size()));
    for (std::size_t j = 0; j < expected.size(); ++j)
        close(actual[j], expected[j], where + "[" + std::to_string(j) + "]");
}
Real projection(Real v, Real lower, Real upper) {
    return std::max(lower, std::min(upper, v));
}

struct Problem {
    int m, n;
    std::vector<double> a, lower, upper, c, row_lower, row_upper;
    Vec x0, y0;
};

// The independently computed ||B||_1 ||B||_infinity certificate.  The runtime
// may round upward by several ulps; it may not silently underestimate it.
Real dense_bound(const Problem &p, const std::vector<std::uint8_t> *mask) {
    Vec col_sum(p.n, 0);
    Real row_max = 0;
    for (int i = 0; i < p.m; ++i) {
        Real row_sum = 0;
        for (int j = 0; j < p.n; ++j) {
            if (mask && (*mask)[j] != HPRLP_XBAR_INTERIOR) continue;
            Real value = std::abs(Real(p.a[i * p.n + j]));
            row_sum += value;
            col_sum[j] += value;
        }
        row_max = std::max(row_max, row_sum);
    }
    return row_max * *std::max_element(col_sum.begin(), col_sum.end());
}
void check_bound(double bound, Real exact, const std::string &where) {
    require(std::isfinite(bound) && bound >= 0, where + " nonfinite/negative");
    require(Real(bound) >= exact, where + " rounded below dense certificate");
    close(bound, exact, where, 2e-12L);
}

struct Oracle {
    const Problem &p;
    Vec x, y, x0, y0, xbar, ybar, xhat, zbar, yobj;
    std::vector<std::uint8_t> mask;
    int k = 0;
    double sigma;
    Oracle(const Problem &problem, double s)
        : p(problem), x(p.x0), y(p.y0), x0(x), y0(y),
          xbar(x), ybar(y), xhat(x), zbar(p.n), yobj(p.m),
          mask(p.n), sigma(s) { begin(); }
    void begin() {
        k = 0;
        for (int j = 0; j < p.n; ++j) {
            mask[j] = std::isfinite(p.lower[j]) && x0[j] == p.lower[j]
                ? HPRLP_XBAR_AT_LOWER
                : std::isfinite(p.upper[j]) && x0[j] == p.upper[j]
                ? HPRLP_XBAR_AT_UPPER : HPRLP_XBAR_INTERIOR;
        }
    }
    void primal(bool normal) {
        for (int j = 0; j < p.n; ++j) {
            Real direction = -Real(p.c[j]);
            for (int i = 0; i < p.m; ++i)
                direction += Real(p.a[i * p.n + j]) * y[i];
            if (!normal && mask[j] != HPRLP_XBAR_INTERIOR) {
                xbar[j] = x0[j];
                zbar[j] = -direction;
            } else {
                xbar[j] = projection(x[j] + Real(sigma) * direction,
                                     p.lower[j], p.upper[j]);
                // Stable projection-based Z: avoid subtracting almost equal
                // xbar and x+sigma*direction before dividing by tiny sigma.
                Real lo = (Real(p.lower[j]) - x[j]) / sigma;
                Real hi = (Real(p.upper[j]) - x[j]) / sigma;
                zbar[j] = direction < lo ? lo - direction
                    : direction > hi ? hi - direction : 0;
            }
            if (normal && mask[j] != HPRLP_XBAR_INTERIOR && xbar[j] != x0[j])
                mask[j] = HPRLP_XBAR_INTERIOR;
            xhat[j] = 2 * xbar[j] - x[j];
        }
    }
    void dual_and_halpern(double lambda) {
        Real product = Real(sigma) * lambda;
        for (int i = 0; i < p.m; ++i) {
            Real argument = -product * y[i];
            for (int j = 0; j < p.n; ++j)
                argument += Real(p.a[i * p.n + j]) * xhat[j];
            yobj[i] = projection(argument, p.row_lower[i], p.row_upper[i]);
            ybar[i] = (yobj[i] - argument) / product;
        }
        const Real a = Real(1) / (k + 2), b = Real(k + 1) / (k + 2);
        for (int j = 0; j < p.n; ++j)
            x[j] = mask[j] != HPRLP_XBAR_INTERIOR ? x0[j]
                : a * x0[j] + b * xhat[j];
        for (int i = 0; i < p.m; ++i)
            y[i] = a * y0[i] + b * (2 * ybar[i] - y[i]);
        ++k;
    }
    void restart(double new_sigma) {
        x = x0 = xbar;
        y = y0 = ybar;
        sigma = new_sigma;
        begin();
    }
};

struct Fixture {
    const Problem &p;
    LP_info_cpu *host = nullptr;
    LP_info_gpu lp{};
    Scaling_info scale{};
    HPRLP_workspace_gpu ws{};
    HPRLP_parameters parameters{};
    HPRLP_sieving_metric_state *metric = nullptr;
    Oracle oracle;
    double global = 0, sieved_bound = 0, lambda = 0;
    const double rho = 0.8; // Note convention: weight of the sieved bound.
    int total = 0;

    Fixture(const Problem &problem, double sigma, bool force_cusparse = true,
            bool force_wide = false)
        : p(problem), oracle(p, sigma) {
        std::vector<std::int64_t> offsets{0};
        std::vector<int> columns;
        std::vector<double> values;
        for (int i = 0; i < p.m; ++i) {
            for (int j = 0; j < p.n; ++j) if (p.a[i * p.n + j] != 0) {
                columns.push_back(j);
                values.push_back(p.a[i * p.n + j]);
            }
            offsets.push_back(static_cast<std::int64_t>(values.size()));
        }
        host = create_model_from_arrays64(p.m, p.n, values.size(), offsets.data(),
            columns.data(), values.data(), p.row_lower.data(), p.row_upper.data(),
            p.lower.data(), p.upper.data(), p.c.data(), false);
        require(host && host->m == p.m && host->n == p.n,
                "fixture dimensions changed during model construction");
        if (force_wide) {
            // The int64 input API intentionally narrows small matrices. Force
            // actual wide storage before transfer, as wide_sparse_gpu_test
            // does, so this fixture exercises the AT.rowPtr64 k0 branch.
            auto *a = host->A;
            require(a->rowPtr && !a->rowPtr64, "unexpected initial fixture width");
            a->rowPtr64 = static_cast<std::int64_t *>(std::malloc(
                (static_cast<std::size_t>(a->row) + 1) * sizeof(std::int64_t)));
            require(a->rowPtr64 != nullptr, "cannot allocate wide fixture offsets");
            for (int row = 0; row <= a->row; ++row) a->rowPtr64[row] = a->rowPtr[row];
            std::free(a->rowPtr);
            a->rowPtr = nullptr;
        }
        copy_lpinfo_to_device(host, &lp);
        if (force_wide) require(lp.A->rowPtr64 && lp.AT->rowPtr64 &&
                               !lp.A->rowPtr && !lp.AT->rowPtr,
                               "wide fixture lost its device A/AT offsets");
        ws.m = p.m; ws.n = p.n;
        allocate_memory(&ws, &lp);
        parameters.CUSPARSE_spmv = force_cusparse;
        parameters.use_presolve = false;
        parameters.use_sieved_matrix = true;
        parameters.use_CR_scaling = false;
        parameters.use_Ruiz_scaling = false;
        parameters.use_Pock_Chambolle_scaling = false;
        parameters.use_bc_scaling = false;
        scaling(&lp, &scale, &parameters, ws.cublasHandle);
        analyze_spmv_pattern(&ws, &parameters);
        ws.sieved_backend_autotune_done = true;
        hprlp_initialize_pair_observation(&ws);
        hprlp_initialize_sieved_matrix_state(&ws);
        upload(ws.x, p.x0, ws.stream); upload(ws.last_x, p.x0, ws.stream);
        upload(ws.x_bar, p.x0, ws.stream); upload(ws.x_hat, p.x0, ws.stream);
        upload(ws.y, p.y0, ws.stream); upload(ws.last_y, p.y0, ws.stream);
        upload(ws.y_bar, p.y0, ws.stream);
        ws.sigma = sigma;
        metric = hprlp_sieving_metric_create(&ws);
        require(metric != nullptr, "metric allocation");
        global = hprlp_sieving_metric_global_bound(metric, &ws);
        const Real expected_global = dense_bound(p, nullptr);
        check_bound(global, expected_global == 0 ? 1 : expected_global, "global bound");
        ws.lambda_max = global;
        hprlp_begin_sieving_epoch(&ws);
        select(0);
        reset_halpern_runtime_params(&ws);
        check_mask(); check_halpern();
    }
    ~Fixture() noexcept {
        // A graph-capture failure can leave the stream in invalidated capture.
        // End and discard that capture before cleanup; cleanup errors must not
        // replace the original exception whose message identifies the failure.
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
        auto cleanup = [](const char *name, auto action) noexcept {
            try { action(); }
            catch (const std::exception &error) {
                std::cerr << "sieving_epoch_gpu_test cleanup (" << name
                          << "): " << error.what() << '\n';
            }
            catch (...) {
                std::cerr << "sieving_epoch_gpu_test cleanup (" << name
                          << "): unknown exception\n";
            }
        };
        cleanup("metric", [&] { hprlp_sieving_metric_destroy(metric); });
        cleanup("sieved", [&] { hprlp_free_sieved_matrix_state(&ws); });
        cleanup("observation", [&] { hprlp_free_pair_observation(&ws); });
        cleanup("workspace", [&] { free_workspace(&ws); });
        cleanup("scaling", [&] { free_scaling_info(&scale); });
        cleanup("LP", [&] { free_lp_info(&lp); });
        cleanup("host", [&] { if (host) free_model(host); });
    }
    void check_mask() {
        auto actual = download(hprlp_sieving_mask(&ws), p.n);
        require(actual == oracle.mask, "epoch mask disagrees with independent set intersection");
        require(hprlp_sieving_has_fixed(&ws) ==
            std::any_of(oracle.mask.begin(), oracle.mask.end(), [](std::uint8_t m) {
                return m != HPRLP_XBAR_INTERIOR;
            }), "has_fixed disagrees with mask");
        require(hprlp_sieving_free_columns(&ws) ==
            std::count(oracle.mask.begin(), oracle.mask.end(), HPRLP_XBAR_INTERIOR),
            "free count disagrees with mask");
    }
    void check_halpern() {
        CUDA_CHECK(cudaStreamSynchronize(ws.stream));
        require(download(ws.halpern_inner, 1)[0] == oracle.k,
                "Halpern inner counter advanced incorrectly");
        auto weights = download(ws.halpern_factors, 2);
        auto metric_parameters = download(ws.Halpern_params, 4);
        require(ws.iteration_lambda == lambda, "unexpected lambda mutation");
        close(metric_parameters[0], ws.sigma, "uploaded sigma", 2e-15L);
        close(metric_parameters[1], Real(ws.sigma) * lambda,
              "uploaded sigma*lambda", 2e-15L);
        close(weights[0], Real(1) / (oracle.k + 2), "Halpern anchor weight", 2e-15L);
        close(weights[1], Real(oracle.k + 1) / (oracle.k + 2),
              "Halpern iterate weight", 2e-15L);
    }
    void select(double previous) {
        sieved_bound = hprlp_sieving_metric_masked_bound(metric, &ws,
                                                hprlp_sieving_mask(&ws));
        check_bound(sieved_bound, dense_bound(p, &oracle.mask), "masked bound");
        require(hprlp_sieving_metric_select_lambda(global, sieved_bound, rho, previous, &lambda),
                "lambda selection failed");
        const Real lower = (1 - Real(rho)) * global + Real(rho) * sieved_bound;
        require(std::isfinite(lambda) && lambda > 0 && lambda >= previous &&
                lambda <= global && Real(lambda) >= lower,
                "lambda violates monotone interval");
        ws.iteration_lambda = lambda;
    }
    void compare_pair(bool normal) {
        CUDA_CHECK(cudaStreamSynchronize(ws.stream));
        const std::string label = "completed=" + std::to_string(total);
        compare(ws.x, oracle.x, label + " x");
        compare(ws.y, oracle.y, label + " y");
        compare(ws.x_hat, oracle.xhat, label + " xhat");
        if (normal) {
            compare(ws.x_bar, oracle.xbar, label + " xbar");
            compare(ws.y_bar, oracle.ybar, label + " ybar");
            compare(ws.z_bar, oracle.zbar, label + " zbar");
            compare(ws.y_obj, oracle.yobj, label + " row projection");
        }
        check_mask(); check_halpern();
    }
    [[noreturn]] void fail_at(const std::string &operation,
                              const std::exception &error) const {
        std::ostringstream context;
        context.precision(17);
        context << operation << " total=" << total << " epoch_k=" << oracle.k
                << " sigma=" << ws.sigma << " lambda=" << lambda
                << " free=" << std::count(oracle.mask.begin(), oracle.mask.end(),
                                           HPRLP_XBAR_INTERIOR)
                << ": " << error.what();
        throw std::runtime_error(context.str());
    }
    void activate() try {
        // Exercise the actual sieved implementation without asserting that
        // this deliberately small fixture has a converged KKT residual.
        HPRLP_residuals residual{};
        residual.KKTx_and_gap_org_bar = 0;
        hprlp_update_sieved_matrix_mode(&ws, &lp, &scale, &parameters,
                                        &residual, total, true, false);
        require(hprlp_sieved_matrix_active(&ws), "sieved path did not activate");
    } catch (const std::exception &error) {
        fail_at("activate", error);
    }
    void step(bool normal) try {
        require(normal || oracle.k > 0, "k0 must be normal");
        auto old_mask = oracle.mask;
        const double old_lambda = lambda;
        oracle.primal(normal);
        if (normal) {
            hprlp_flush_sieved_matrix_state(&ws);
            hprlp_snapshot_pair_input(&ws);
            update_zx_check_gpu(&ws);
            require(hprlp_sieving_after_normal_x(&ws) == (oracle.mask != old_mask),
                    "release report disagrees with actual projected values");
            check_mask();
            hprlp_sieving_prepare_normal_operator(&ws);
            if (oracle.mask != old_mask) select(lambda);
            else require(std::memcmp(&lambda, &old_lambda, sizeof(double)) == 0,
                         "unchanged matrix changed lambda");
            upload_halpern_iter_params_if_needed(&ws);
            update_y_check_gpu(&ws);
            advance_halpern_factors(&ws);
            hprlp_sync_sieved_matrix_state_from_full(&ws);
        } else {
            require(hprlp_sieved_matrix_active(&ws), "sieved step without sieved path");
            require(hprlp_launch_sieved_matrix_iterations(&ws, total, 0, 1) == 1,
                    "unexpected sieved iteration count");
            hprlp_flush_sieved_matrix_state(&ws);
        }
        oracle.dual_and_halpern(lambda);
        ++total;
        compare_pair(normal);
        if (!normal) observe(true);
    } catch (const std::exception &error) {
        fail_at(normal ? "step normal=true" : "step normal=false", error);
    }
    void observe(bool sieved) {
        CUDA_CHECK(cudaStreamSynchronize(ws.stream));
        const auto x_before = download(ws.x, p.n);
        const auto y_before = download(ws.y, p.m);
        const auto anchor_before = download(ws.last_x, p.n);
        const auto factors_before = download(ws.halpern_factors, 2);
        hprlp_materialize_pair_output(&ws, sieved ? hprlp_sieving_mask(&ws) : nullptr);
        CUDA_CHECK(cudaStreamSynchronize(ws.stream));
        require(download(ws.x, p.n) == x_before && download(ws.y, p.m) == y_before &&
                download(ws.last_x, p.n) == anchor_before &&
                download(ws.halpern_factors, 2) == factors_before,
                "observing the last graph pair changed accepted state");
        compare_pair(true);
    }
    void batch(bool sieved) try {
        require(oracle.k > 0, "epoch first pair must precede a batch");
        if (sieved) {
            require(hprlp_sieved_matrix_active(&ws), "sieved batch not active");
            require(hprlp_launch_sieved_matrix_iterations(
                &ws, total, 0, HPRLP_NORMAL_GRAPH_BATCH_SIZE) == HPRLP_NORMAL_GRAPH_BATCH_SIZE,
                "sieved batch launch did not report its actual size");
            hprlp_flush_sieved_matrix_state(&ws);
        } else {
            require(!hprlp_sieving_has_fixed(&ws), "full graph test requires N empty");
            if (!ws.graph_initialized) rebuild_cuda_graph(&ws);
            CUDA_CHECK(cudaGraphLaunch(ws.graph_exec_batch, ws.stream));
        }
        for (int k = 0; k < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++k) {
            oracle.primal(!sieved);
            oracle.dual_and_halpern(lambda);
            ++total;
        }
        observe(sieved);
    } catch (const std::exception &error) {
        fail_at(sieved ? "batch sieved=true" : "batch sieved=false", error);
    }
    void restart(double sigma) try {
        // Same ordering as the runtime: materialize old sieved state before
        // do_restart changes the anchors. begin must never restore old state.
        hprlp_flush_sieved_matrix_state(&ws);
        CUDA_CHECK(cudaStreamSynchronize(ws.stream));
        HPRLP_restart restart{};
        restart.restart_flag = 1;
        do_restart(&ws, &restart);
        CUDA_CHECK(cudaDeviceSynchronize());
        oracle.restart(sigma);
        ws.sigma = sigma;
        const auto previous_mask = download(hprlp_sieving_mask(&ws), p.n);
        hprlp_begin_sieving_epoch(&ws);
        select(0);
        upload_halpern_iter_params_if_needed(&ws);
        upload_halpern_restart_params(&ws, &restart);
        CUDA_CHECK(cudaStreamSynchronize(ws.stream));
        if (download(hprlp_sieving_mask(&ws), p.n) != previous_mask)
            require(!hprlp_sieved_matrix_active(&ws), "changed mask retained incompatible sieved storage");
        compare(ws.last_x, oracle.x0, "new x anchor");
        compare(ws.last_y, oracle.y0, "new y anchor");
        check_mask(); check_halpern();
    } catch (const std::exception &error) {
        fail_at("restart requested_sigma=" + std::to_string(sigma), error);
    }
};

Problem mixed_problem() {
    Problem p{3, 16};
    p.a.resize(p.m * p.n);
    for (int i = 0; i < p.m; ++i) for (int j = 0; j < p.n; ++j)
        p.a[i * p.n + j] = ((i + j) % 3 == 0 ? -1 : 1) * (1 + j % 4) / 16.0;
    p.lower.assign(p.n, 1); p.upper.assign(p.n, inf);
    p.c.assign(p.n, 1000); p.x0.assign(p.n, 1);
    p.lower[0] = 1; p.upper[0] = 3; p.c[0] = -64;
    p.lower[1] = -2; p.upper[1] = 2; p.c[1] = 0.3; p.x0[1] = 0.25;
    p.lower[2] = 2; p.upper[2] = 2; p.x0[2] = 2;
    p.lower[3] = -inf; p.upper[3] = -1; p.x0[3] = -1; p.c[3] = -1000;
    p.row_lower = {-2, -1, 0.5}; p.row_upper = {3, 4, 0.5};
    p.y0 = {0.25, -0.125, 0.5};
    return p;
}
void test_trajectory() {
    const auto p = mixed_problem();
    for (double sigma : {0.125, 1.0, 3.0, 100.0}) {
        Fixture f(p, sigma);
        require(f.oracle.mask[0] == HPRLP_XBAR_AT_LOWER, "initial finite bound");
        // Nonuniform observation choices, not a prescribed-period solver.
        for (const std::set<int> normal : {std::set<int>{0, 2, 7, 11},
                                           std::set<int>{0, 1, 4, 9}}) {
            const int length = *normal.rbegin() + 1;
            for (int k = 0; k < length; ++k) {
                f.step(normal.count(k) != 0);
                if (k == 0) f.activate();
            }
            f.restart(sigma == 100 ? 0.5 : sigma * 2);
        }
        f.step(true); f.activate(); f.batch(true); f.step(true);
    }
}
void test_permanent_release_and_refix() {
    // Infeasibility is intentional: it gives unambiguous, exact projections
    // from lower to upper and back. This tests updates, not solve status.
    Problem p{1, 1, {1}, {0}, {1}, {0}, {-1}, {-1}, {0}, {2}};
    Fixture f(p, 1);
    f.step(true);
    require(f.oracle.xbar[0] == 1 && f.oracle.mask[0] == HPRLP_XBAR_INTERIOR,
            "opposite-bound projection must release");
    f.step(true);
    require(f.oracle.xbar[0] == 0 && f.oracle.mask[0] == HPRLP_XBAR_INTERIOR,
            "return to original bound must not refix within epoch");
    f.restart(0.5);
    require(f.oracle.mask[0] == HPRLP_XBAR_AT_LOWER,
            "real restart may refix a formerly released coordinate");
    f.step(true);
}
void test_five_percent_physical_entry();
void test_empty_and_full_free_sets() {
    Problem all_fixed{2, 3, {1, 2, -0.5, -2, 1, 3},
        {1, -2, 0.5}, {1, -2, 0.5}, {1, 2, -3},
        {-2, 1}, {3, 1}, {1, -2, 0.5}, {0.25, -0.5}};
    for (double sigma : {0.25, 4.0}) {
        Fixture f(all_fixed, sigma);
        require(f.sieved_bound == 0, "empty B must have zero squared norm");
        f.step(true); f.activate();
        for (int k = 1; k < 5; ++k) f.step(k == 3);
    }
    Problem all_free{2, 3, {1, 2, -0.5, -2, 1, 3},
        {-inf, -inf, -inf}, {inf, inf, inf}, {0.25, -0.5, 1},
        {-2, 1}, {3, 1}, {0.2, -0.4, 0.5}, {0.25, -0.5}};
    Fixture f(all_free, 0.5);
    require(!hprlp_sieving_has_fixed(&f.ws), "unbounded anchors are all free");
    for (int k = 0; k < 7; ++k) f.step(true);
    f.batch(false); f.step(true);
}
void test_fast_full_mask_tracking() {
    for (bool zero_anchors : {false, true}) {
        auto p = mixed_problem();
        if (zero_anchors) {
            p.lower.assign(p.n, 0); p.upper.assign(p.n, inf);
            p.x0.assign(p.n, 0);
        }
        Fixture f(p, 0.5);
        hprlp_free_pair_observation(&f.ws);
        require(f.ws.pair_observation == nullptr, "production fast test allocated replay state");
        f.lambda = f.ws.iteration_lambda = f.global;
        upload_halpern_iter_params_if_needed(&f.ws);
        f.step(true);
        require(hprlp_sieving_full_graph_allowed(&f.ws), "global full graph unnecessarily blocked");
        rebuild_cuda_graph(&f.ws);
        // Reuse the same captured graph after a normal recount, then exercise
        // its batched form. Device release counts must survive cached launches.
        for (int launch = 0; launch < 3; ++launch) {
            const int count = launch == 2 ? HPRLP_NORMAL_GRAPH_BATCH_SIZE : 1;
            CUDA_CHECK(cudaGraphLaunch(launch == 2 ? f.ws.graph_exec_batch :
                                       f.ws.graph_exec, f.ws.stream));
            for (int k = 0; k < count; ++k) {
                f.oracle.primal(true);
                for (int j = 0; j < p.n; ++j)
                    if (f.oracle.x0[j] != 0) f.oracle.mask[j] = HPRLP_XBAR_INTERIOR;
                f.oracle.dual_and_halpern(f.lambda);
                ++f.total;
            }
            CUDA_CHECK(cudaStreamSynchronize(f.ws.stream));
            compare(f.ws.x, f.oracle.x, "fast full X");
            compare(f.ws.y, f.oracle.y, "fast full Y");
            require(download(hprlp_sieving_mask(&f.ws), p.n) == f.oracle.mask,
                    "fast full retained an invalid fixed column");
            // Recount using the last pair's actual projection. This test uses
            // cuSPARSE, which materializes x_hat, but production does not rely on it.
            upload(f.ws.x_bar, f.oracle.xbar, f.ws.stream);
            hprlp_sieving_after_normal_x(&f.ws);
            f.check_mask(); f.check_halpern();
        }
    }
}

void test_numerical_epoch_metric() {
    Problem p{1, 16};
    p.a.assign(p.n, 1); p.lower.assign(p.n, 0); p.upper.assign(p.n, 2);
    p.c.assign(p.n, 100); p.c[0] = -1; p.c[1] = -2;
    p.x0.assign(p.n, 0); p.x0[0] = 0.5;
    p.row_lower = p.row_upper = {1}; p.y0 = {0};
    struct Snapshot {
        std::vector<double> values;
        std::vector<std::uint8_t> mask;
        int inner;
        bool engaged;
    };
    // Compare canonical mathematical state, including observations and anchor,
    // at every normal and following sieved pair. Scratch SpMV buffers are not
    // part of the recurrence and need not have identical contents.
    auto snapshot = [&](Fixture &f) {
        CUDA_CHECK(cudaStreamSynchronize(f.ws.stream));
        Snapshot result;
        result.values = {f.lambda, f.ws.sigma};
        auto append = [&](const double *pointer, int count) {
            const auto values = download(pointer, count);
            for (double value : values)
                require(std::isfinite(value), "nonfinite eager/deferred state");
            result.values.insert(result.values.end(), values.begin(), values.end());
        };
        for (const double *pointer : {f.ws.x, f.ws.x_bar, f.ws.x_hat,
                                      f.ws.z_bar, f.ws.last_x}) append(pointer, p.n);
        for (const double *pointer : {f.ws.y, f.ws.y_bar, f.ws.y_obj,
                                      f.ws.last_y}) append(pointer, p.m);
        append(f.ws.halpern_factors, 2);
        append(f.ws.Halpern_params, 4);
        result.mask = download(hprlp_sieving_mask(&f.ws), p.n);
        result.inner = download(f.ws.halpern_inner, 1)[0];
        result.engaged = f.ws.sieved_lambda_engaged;
        return result;
    };
    for (bool fused_x : {false, true}) for (bool fused_y : {false, true})
    for (bool sieved_lambda_enabled : {false, true}) {
        std::vector<Snapshot> eager_states;
        double eager_initial_lambda = 0;
        for (bool deferred_gather : {false, true}) {
            Fixture f(p, 0.125, false);
            f.ws.x_backend = fused_x ? HPRLPXBackend::GenericFused : HPRLPXBackend::ScaledCusparse;
            f.ws.y_backend = fused_y ? HPRLPYBackend::GenericFused : HPRLPYBackend::ScaledCusparse;
            f.ws.sieved_use_fused_x = fused_x;
            f.ws.sieved_use_fused_y = fused_y;
            f.ws.iteration_lambda = f.global;
            f.parameters.use_sieved_lambda = sieved_lambda_enabled;
            f.parameters.sieved_lambda_rho = 0.95;
            f.parameters.sieved_lambda_min_drop = 0;
            f.activate();
            HPRLP_residuals residual{};
            residual.is_updated = true;
            require(hprlp_update_epoch_sieved_lambda(
                &f.ws, &f.parameters, &residual, 0, true),
                "initial numerical metric selection failed");
            require(f.ws.sieved_lambda_engaged == sieved_lambda_enabled,
                    "numerical metric engagement disagrees with sieved-lambda switch");
            require(sieved_lambda_enabled ? f.ws.iteration_lambda < f.global
                                  : f.ws.iteration_lambda == f.global,
                    "initial sieved/global metric mismatch");
            f.lambda = f.ws.iteration_lambda;
            if (!deferred_gather) eager_initial_lambda = f.lambda;
            else require(f.lambda == eager_initial_lambda,
                         "gather timing changed initial numerical lambda");
            upload_halpern_iter_params_if_needed(&f.ws);
            std::size_t checkpoint = 0;
            auto record = [&] {
                auto actual = snapshot(f);
                if (!deferred_gather) eager_states.push_back(actual);
                else {
                    require(checkpoint < eager_states.size(), "extra deferred checkpoint");
                    const auto &expected = eager_states[checkpoint];
                    require(actual.mask == expected.mask && actual.inner == expected.inner &&
                            actual.engaged == expected.engaged,
                            "gather timing changed mask, Halpern counter or engagement");
                    require(actual.values.size() == expected.values.size(), "state size mismatch");
                    // Lambda must be unchanged exactly; vector equality uses
                    // the same finite, tight tolerance as the dense oracle.
                    require(actual.values[0] == expected.values[0],
                            "gather timing changed numerical lambda");
                    for (std::size_t j = 0; j < actual.values.size(); ++j)
                        close(actual.values[j], expected.values[j],
                              "eager/deferred checkpoint=" + std::to_string(checkpoint) +
                              " state=" + std::to_string(j));
                }
                ++checkpoint;
            };
            for (int step = 0; step < 4; ++step) {
                const auto old_mask = f.oracle.mask;
                const double previous = f.lambda;
                f.oracle.primal(true);
                hprlp_flush_sieved_matrix_state(&f.ws);
                update_zx_check_gpu(&f.ws);
                const bool changed = hprlp_sieving_after_normal_x(&f.ws);
                require(changed == (old_mask != f.oracle.mask), "numerical metric mask mismatch");
                if (deferred_gather) hprlp_sieving_prepare_normal_operator(&f.ws);
                else hprlp_sieving_finish_normal(&f.ws);
                HPRLP_sieved_column_view view{};
                require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                        view.unified_support && view.base_columns == 2 &&
                        view.delta_columns == 0 && view.unified_appends == 1 &&
                        view.unified_repacks == 1,
                        "intra-epoch release did not append and repack one unified support");
                if (changed) require(hprlp_update_epoch_sieved_lambda(
                    &f.ws, &f.parameters, &residual, f.total, false),
                    "released operator estimate failed");
                f.lambda = f.ws.iteration_lambda;
                require(f.lambda >= previous && f.lambda <= f.global,
                        "numerical epoch metric decreased");
                if (!changed) require(f.lambda == previous, "same operator changed metric");
                if (step == 0 && sieved_lambda_enabled)
                    require(f.lambda > previous, "same-pair released column omitted from estimate");
                if (!sieved_lambda_enabled) require(f.lambda == f.global, "sieved lambda OFF changed global lambda");
                upload_halpern_iter_params_if_needed(&f.ws);
                update_y_check_gpu(&f.ws);
                advance_halpern_factors(&f.ws);
                hprlp_sync_sieved_matrix_state_from_full(&f.ws);
                f.oracle.dual_and_halpern(f.lambda); ++f.total;
                f.compare_pair(true);
                record();
                // Consume the refreshed sieved state immediately. A second
                // normal gather would conceal stale sieved X or scaled Y.
                f.step(false);
                record();
            }
            require(checkpoint == eager_states.size(), "missing deferred checkpoint");
        }
    }
}

void test_packed_dictionary_scaled_y_sync() {
    // Maintenance counters prove graph reuse. Disable the profiler's separate
    // repeated-kernel timings so this remains a four-pair correctness fixture.
    struct ScopedEnvironment {
        const char *name;
        bool existed;
        std::string previous;
        ScopedEnvironment(const char *key, const char *value)
            : name(key), existed(std::getenv(key) != nullptr),
              previous(existed ? std::getenv(key) : "") {
            require(setenv(name, value, 1) == 0, "cannot configure test profile");
        }
        ~ScopedEnvironment() {
            if (existed) (void)setenv(name, previous.c_str(), 1);
            else (void)unsetenv(name);
        }
    } profile("HPRLP_PROFILE_SIEVED", "1"),
      profile_start("HPRLP_PROFILE_SIEVED_MIN_ITERATION", "2147483647"),
      profile_schedule("HPRLP_PROFILE_SIEVED_ITERATIONS", "");
    auto capture_output = [](const auto &action) {
        std::ostringstream output;
        std::ostream saved(nullptr);
        saved.copyfmt(std::cout);
        auto *previous = std::cout.rdbuf(output.rdbuf());
        try {
            action();
        } catch (...) {
            std::cout.rdbuf(previous);
            std::cout.copyfmt(saved);
            throw;
        }
        std::cout.rdbuf(previous);
        std::cout.copyfmt(saved);
        return output.str();
    };

    Problem p{1, 16};
    p.a.assign(p.n, 2); p.lower.assign(p.n, 0); p.upper.assign(p.n, 2);
    p.c.assign(p.n, 100); p.c[0] = -1; p.c[1] = -2;
    p.x0.assign(p.n, 0); p.x0[0] = 0.5;
    p.row_lower = p.row_upper = {1}; p.y0 = {0};
    for (bool sieved_lambda_enabled : {false, true}) {
        Fixture f(p, 0.125, false);
        prepare_unit_operators(&f.ws, &f.scale);
        require(f.ws.dictionary_operator_x_ready &&
                f.ws.packed_dictionary_storage == HPRLPPackedDictionaryStorage::PackedU32 &&
                f.ws.AT_dictionary_packed_u32 && f.ws.inverse_row_norm &&
                f.ws.inverse_col_norm && f.ws.unit_scaled_y,
                "packed dictionary fixture lacks certified operator/cache");
        f.parameters.autotune_verbose = true;
        f.parameters.use_sieved_lambda = sieved_lambda_enabled;
        f.parameters.sieved_lambda_rho = 0.95;
        f.parameters.sieved_lambda_min_drop = 0;
        f.ws.x_backend = HPRLPXBackend::PackedDictionary;
        f.ws.y_backend = HPRLPYBackend::ScaledCusparse;
        f.ws.iteration_lambda = f.global;
        const auto activation = capture_output([&] { f.activate(); });
        require(activation.find("sieved backends: x=packed-dictionary, y=cusparse") !=
                    std::string::npos,
                "fixture did not select packed dictionary X / cuSPARSE Y: " + activation);
        HPRLP_residuals residual{};
        residual.is_updated = true;
        require(hprlp_update_epoch_sieved_lambda(
                    &f.ws, &f.parameters, &residual, 0, true),
                "dictionary initial metric selection failed");
        require(f.ws.sieved_lambda_engaged == sieved_lambda_enabled,
                "dictionary sieved metric engagement disagrees with switch");
        f.lambda = f.ws.iteration_lambda;
        require(sieved_lambda_enabled ? f.lambda < f.global : f.lambda == f.global,
                "dictionary initial sieved/global metric mismatch");
        upload_halpern_iter_params_if_needed(&f.ws);
        for (int normal_pair = 0; normal_pair < 2; ++normal_pair) {
            const auto old_mask = f.oracle.mask;
            const double previous_lambda = f.lambda;
            f.oracle.primal(true);
            hprlp_flush_sieved_matrix_state(&f.ws);
            update_zx_check_gpu(&f.ws);
            const bool changed = hprlp_sieving_after_normal_x(&f.ws);
            require(changed == (old_mask != f.oracle.mask) &&
                        changed == (normal_pair == 0),
                    "dictionary fixture must release once then retain the same set");
            hprlp_sieving_prepare_normal_operator(&f.ws);
            if (changed) require(hprlp_update_epoch_sieved_lambda(
                &f.ws, &f.parameters, &residual, f.total, false),
                "dictionary released operator metric selection failed");
            f.lambda = f.ws.iteration_lambda;
            require(f.lambda >= previous_lambda && f.lambda <= f.global,
                    "dictionary metric decreased or exceeded the global bound");
            if (changed && sieved_lambda_enabled)
                require(f.lambda > previous_lambda && f.lambda < f.global,
                        "dictionary release did not retain an updated sieved metric");
            if (!changed) require(f.lambda == previous_lambda,
                                  "unchanged dictionary operator changed metric");
            if (!sieved_lambda_enabled) require(f.lambda == f.global,
                                        "dictionary sieved lambda OFF changed the global metric");
            upload_halpern_iter_params_if_needed(&f.ws);
            CUDA_CHECK(cudaStreamSynchronize(f.ws.stream));
            const auto cache_before_y = download(f.ws.unit_scaled_y, p.m);
            update_y_check_gpu(&f.ws);
            advance_halpern_factors(&f.ws);
            CUDA_CHECK(cudaStreamSynchronize(f.ws.stream));
            // Unlike a dictionary/dictionary pair, this mixed pair has no
            // canonical-Y cache refresh that could conceal a missing sync.
            require(download(f.ws.unit_scaled_y, p.m) == cache_before_y,
                    "mixed pair unexpectedly refreshed scaled Y before sieved sync");
            const auto y_after = download(f.ws.y, p.m);
            const auto inverse_row_norm = download(f.ws.inverse_row_norm, p.m);
            require(std::abs(y_after[0] * inverse_row_norm[0] - cache_before_y[0]) > 1e-8,
                    "dictionary fixture did not produce a distinguishable stale cache");
            hprlp_sync_sieved_matrix_state_from_full(&f.ws);
            CUDA_CHECK(cudaStreamSynchronize(f.ws.stream));
            const auto cache_after = download(f.ws.unit_scaled_y, p.m);
            for (int row = 0; row < p.m; ++row)
                close(cache_after[row], Real(y_after[row]) * inverse_row_norm[row],
                      "dictionary scaled Y after normal sync");
            f.oracle.dual_and_halpern(f.lambda); ++f.total;
            f.compare_pair(true);
            f.step(false);
            const auto maintenance = capture_output([&] {
                hprlp_print_sieved_matrix_profile(&f.ws);
            });
            require(maintenance.find("graph_capture: calls=1 ") != std::string::npos,
                    "unchanged dictionary set did not reuse its sieved graph: " + maintenance);
            HPRLP_results results{};
            hprlp_collect_sieved_matrix_results(&f.ws, &results);
            require(results.sieved_active_iterations == normal_pair + 1,
                    "dictionary sieved iteration count disagrees with the oracle");
        }
    }
}

HPRLP_results epoch_results(Fixture &f) {
    HPRLP_results result{};
    hprlp_collect_sieved_matrix_results(&f.ws, &result);
    return result;
}

// Exercise the production entry points, independently deriving C and R from
// dense data. The older fixtures intentionally initialize N_-1 immediately.
bool production_k0(Fixture &f, double residual_value = 0, bool fresh = true,
                   bool candidate_ready = false) {
    require(f.oracle.k == 0, "production k0 helper used outside a restart boundary");
    const auto old_mask = download(hprlp_sieving_mask(&f.ws), f.p.n);
    const bool had_operator = hprlp_sieved_matrix_active(&f.ws);
    const auto before = epoch_results(f);
    f.ws.iteration_lambda = f.lambda = f.global;
    f.ws.sieved_lambda_engaged = false;
    upload_halpern_iter_params_if_needed(&f.ws);
    const auto anchor = download(f.ws.last_x, f.p.n);
    const auto y_anchor = download(f.ws.last_y, f.p.m);
    const auto current_x = download(f.ws.x, f.p.n);
    const auto current_y = download(f.ws.y, f.p.m);
    const double sigma = f.ws.sigma;
    hprlp_prepare_sieving_epoch(&f.ws);
    require(hprlp_sieving_epoch_pending(&f.ws) &&
            !hprlp_sieved_matrix_active(&f.ws) &&
            !hprlp_sieving_has_fixed(&f.ws) &&
            hprlp_sieving_mask(&f.ws) == nullptr &&
            hprlp_sieving_free_columns(&f.ws) == f.p.n &&
            !hprlp_sieving_full_graph_allowed(&f.ws),
            "pending epoch exposed old support or allowed a noncanonical k0");
    HPRLP_sieved_column_view hidden{};
    require(!hprlp_get_sieved_column_view(&f.ws, &hidden),
            "pending epoch exposed the old sieved view");
    HPRLP_residuals residual{};
    residual.is_updated = true;
    // These calls must not restore dormant vectors or consume a checkpoint.
    hprlp_flush_sieved_matrix_state(&f.ws);
    hprlp_sync_sieved_matrix_state_from_full(&f.ws);
    hprlp_update_sieved_matrix_mode(&f.ws, &f.lp, &f.scale, &f.parameters,
                                    &residual, f.total, true, false);
    require(download(f.ws.x, f.p.n) == current_x &&
            download(f.ws.y, f.p.m) == current_y,
            "dormant sieved state overwrote the new restart point");
    const auto pending = epoch_results(f);
    require(pending.sieved_activation_checks == before.sieved_activation_checks &&
            pending.sieved_rebuilds == before.sieved_rebuilds &&
            pending.sieved_lambda_estimates == before.sieved_lambda_estimates,
            "pre-X pending epoch built, estimated, or consumed a checkpoint");

    f.oracle.primal(true);
    const auto candidate = f.oracle.mask;
    auto retained = candidate;
    long long candidate_nnz = 0, retained_nnz = 0, total_nnz = 0;
    for (int j = 0; j < f.p.n; ++j) {
        if (old_mask[j] == HPRLP_XBAR_INTERIOR)
            retained[j] = HPRLP_XBAR_INTERIOR;
        for (int i = 0; i < f.p.m; ++i) if (f.p.a[i * f.p.n + j] != 0) {
            ++total_nnz;
            candidate_nnz += candidate[j] != HPRLP_XBAR_INTERIOR;
            retained_nnz += retained[j] != HPRLP_XBAR_INTERIOR;
        }
    }
    const long long saved = candidate_nnz - retained_nnz;
    const bool choose_candidate = !had_operator ||
        (saved > 0 && 5 * saved >= 2 * (total_nnz - retained_nnz));
    f.oracle.mask = choose_candidate ? candidate : retained;
    update_zx_check_gpu(&f.ws);
    const auto projected_x = download(f.ws.x, f.p.n);
    const auto projected_hat = download(f.ws.x_hat, f.p.n);
    hprlp_sieving_finish_epoch_after_x(&f.ws);
    require(!hprlp_sieving_epoch_pending(&f.ws), "k0 selection remained pending");
    f.check_mask();
    require(download(f.ws.x, f.p.n) == projected_x &&
            download(f.ws.x_hat, f.p.n) == projected_hat &&
            download(f.ws.last_x, f.p.n) == anchor &&
            download(f.ws.last_y, f.p.m) == y_anchor &&
            download(f.ws.halpern_inner, 1)[0] == 0 && f.ws.sigma == sigma,
            "post-X support selection restored stale X or changed restart state");
    residual.KKTx_and_gap_org_bar = residual.err_Rp_org_bar =
        residual.err_Rd_org_bar = residual.rel_gap_bar = residual_value;
    hprlp_update_sieved_matrix_mode(&f.ws, &f.lp, &f.scale, &f.parameters,
                                    &residual, f.total, fresh, true, candidate_ready);
    if (!hprlp_sieved_matrix_active(&f.ws))
        std::fill(f.oracle.mask.begin(), f.oracle.mask.end(), HPRLP_XBAR_INTERIOR);
    require(hprlp_update_epoch_sieved_lambda(&f.ws, &f.parameters, &residual,
                                           f.total, true),
            "post-X initial numerical metric failed");
    f.lambda = f.ws.iteration_lambda;
    require(epoch_results(f).sieved_activation_checks ==
                before.sieved_activation_checks + (fresh ? 1 : 0),
            "k0 consumed the fresh checkpoint more than once");
    if (f.ws.sieved_lambda_engaged) {
        // The rank-one fixtures have the exact nonzero eigenvalue sum(a_j^2)
        // over post-X free columns, independently of backend/scaling caches.
        require(f.p.m == 1, "epoch k0 oracle requires a rank-one fixture");
        double raw = 0;
        for (int j = 0; j < f.p.n; ++j)
            if (f.oracle.mask[j] == HPRLP_XBAR_INTERIOR)
                raw += f.p.a[j] * f.p.a[j];
        close(f.lambda, hprlp_blend_sieved_lambda_estimate(
            raw, f.global, f.parameters.sieved_lambda_rho),
            "k0 metric did not use the post-X support", 2e-10L);
    } else require(f.lambda == f.global, "unengaged k0 metric is not global");
    // Selection is single-shot; repeating its API must not refix a column.
    hprlp_sieving_finish_epoch_after_x(&f.ws);
    f.check_mask();
    upload_halpern_iter_params_if_needed(&f.ws);
    update_y_check_gpu(&f.ws);
    advance_halpern_factors(&f.ws);
    hprlp_sync_sieved_matrix_state_from_full(&f.ws);
    f.oracle.dual_and_halpern(f.lambda);
    ++f.total;
    f.compare_pair(true);
    return choose_candidate;
}

// Exercise the actual production k0 call order, not just a host policy.
void test_five_percent_physical_entry() {
    for (int free : {4, 5, 6}) for (bool metric : {false, true}) {
        Problem p{1, 100, std::vector<double>(100, 1),
            std::vector<double>(100, 0), std::vector<double>(100, 0),
            std::vector<double>(100, 0), {-inf}, {inf}, Vec(100, 0), {0}};
        for (int j = 0; j < free; ++j) { p.lower[j] = -inf; p.upper[j] = inf; }
        Fixture f(p, .125);
        f.parameters.use_sieved_lambda = metric;
        production_k0(f, 10);
        require(hprlp_sieved_matrix_active(&f.ws) == (free < 5),
                "k0 actual column support violated strict five-percent gate");
        require(f.lambda == f.global && epoch_results(f).sieved_lambda_estimates == 0,
                "physical threshold bypass relaxed the separate lambda gate");
        if (free < 5) {
            f.step(false);
        } else {
            require(!hprlp_sieving_has_fixed(&f.ws), "rejected k0 retained a fixed subset");
            // A later fresh, arbitrarily good residual cannot reopen the epoch.
            f.step(true);
            HPRLP_residuals residual{};
            residual.is_updated = true;
            for (int i = 0; i < 4; ++i)
                hprlp_update_sieved_matrix_mode(&f.ws, &f.lp, &f.scale, &f.parameters,
                                                &residual, f.total + i, true, false, true);
            require(!hprlp_sieved_matrix_active(&f.ws) &&
                    epoch_results(f).sieved_rebuilds == 0,
                    "late residual/stability observation reopened a rejected epoch");
            f.step(true);
            f.restart(.125);
            production_k0(f, 1e-3);
            require(hprlp_sieved_matrix_active(&f.ws), "next restart could not admit sieving");
            f.step(false);
        }
    }
    // No fresh normal evidence (including the initial diagnostic) seals k0.
    Problem p{1, 100, std::vector<double>(100, 1), std::vector<double>(100, 0), std::vector<double>(100, 0),
        std::vector<double>(100, 0), {-inf}, {inf}, Vec(100, 0), {0}};
    Fixture f(p, .125);
    production_k0(f, 0, false);
    require(!hprlp_sieved_matrix_active(&f.ws) && !hprlp_sieving_has_fixed(&f.ws),
            "missing k0 checkpoint did not close admission");
    std::cout << "PASS k0-only column admission: 4/5/6%, metric ON/OFF, late gate, restart\n";
}

void test_epoch_candidate_and_exit() {
    // A stable pre-restart direction observation can authorize k0 at 40%,
    // but cannot waive the actual support's residual gate.
    for (bool ready : {false, true}) for (double residual : {1e-4, 10.0}) {
        Problem p{1, 20, std::vector<double>(20, 1),
            std::vector<double>(20, 0), std::vector<double>(20, 0),
            std::vector<double>(20, 0), {-inf}, {inf}, Vec(20, 0), {0}};
        for (int j = 0; j < 8; ++j) { p.lower[j] = -inf; p.upper[j] = inf; }
        Fixture f(p, .125);
        f.parameters.use_sieved_lambda = false;
        production_k0(f, residual, true, ready);
        require(hprlp_sieved_matrix_active(&f.ws) == (ready && residual < 1e-2),
                "k0 candidate readiness waived a gate or was ignored");
    }

    // Exit an already engaged local metric at a later checkpoint. The next
    // full Y must use global lambda, and good residuals cannot reopen support.
    Problem p{1, 16};
    p.a.assign(p.n, 1); p.lower.assign(p.n, 0); p.upper.assign(p.n, 2);
    p.c.assign(p.n, 100); p.c[0] = -1; p.c[1] = -2;
    p.x0.assign(p.n, 0); p.x0[0] = .5;
    p.row_lower = p.row_upper = {1}; p.y0 = {0};
    Fixture f(p, .125);
    f.parameters.use_sieved_lambda = true;
    f.parameters.sieved_lambda_min_drop = 0;
    production_k0(f);
    require(f.ws.sieved_lambda_engaged && f.lambda < f.global,
            "exit fixture did not start with a local metric");
    f.step(false);
    HPRLP_residuals residual{};
    residual.is_updated = true;
    residual.KKTx_and_gap_org_bar = 10;
    hprlp_update_sieved_matrix_mode(&f.ws, &f.lp, &f.scale, &f.parameters,
                                    &residual, f.total, true, true);
    require(!hprlp_sieved_matrix_active(&f.ws) && !hprlp_sieving_has_fixed(&f.ws),
            "profitability exit retained sieved support");
    std::fill(f.oracle.mask.begin(), f.oracle.mask.end(), HPRLP_XBAR_INTERIOR);
    f.oracle.primal(true);
    update_zx_check_gpu(&f.ws);
    require(!hprlp_sieving_after_normal_x(&f.ws),
            "cleared support reported another release");
    hprlp_sieving_prepare_normal_operator(&f.ws);
    require(hprlp_update_epoch_sieved_lambda(&f.ws, &f.parameters, &residual,
                                           f.total, false), "exit metric update failed");
    f.lambda = f.ws.iteration_lambda;
    require(f.lambda == f.global, "exit did not restore global before Y");
    upload_halpern_iter_params_if_needed(&f.ws);
    update_y_check_gpu(&f.ws);
    advance_halpern_factors(&f.ws);
    f.oracle.dual_and_halpern(f.lambda); ++f.total;
    f.compare_pair(true);
    residual.KKTx_and_gap_org_bar = 0;
    hprlp_update_sieved_matrix_mode(&f.ws, &f.lp, &f.scale, &f.parameters,
                                    &residual, f.total, true, false, true);
    require(!hprlp_sieved_matrix_active(&f.ws), "exited epoch reentered sieving");
    std::cout << "PASS k0 stable candidate and same-pair global fallback oracle\n";
}

Problem restart_policy_problem() {
    Problem p{1, 32};
    p.a.assign(p.n, 1); p.lower.assign(p.n, 1); p.upper.assign(p.n, 3);
    p.c.assign(p.n, 0); p.x0.assign(p.n, 1);
    std::fill_n(p.x0.begin(), 6, 2);
    p.row_lower = p.row_upper = {0}; p.y0 = {-0.25};
    return p;
}

void install_restart_point(Fixture &f, const Vec &x, double y) {
    hprlp_flush_sieved_matrix_state(&f.ws);
    // A controlled normal point, followed by the actual restart
    // routine; the old sieved payload intentionally retains different X/Y.
    upload(f.ws.x_bar, x, f.ws.stream);
    upload(f.ws.y_bar, Vec(f.p.m, y), f.ws.stream);
    f.oracle.xbar = x; f.oracle.ybar = Vec(f.p.m, y);
    HPRLP_restart restart{};
    restart.restart_flag = 1;
    do_restart(&f.ws, &restart);
    hprlp_restart_sieved_lambda_epoch(&f.ws, f.total);
    f.oracle.restart(f.ws.sigma);
    upload_halpern_restart_params(&f.ws, &restart);
    compare(f.ws.last_x, x, "installed restart anchor");
}

void test_post_x_initial_metric() {
    Problem p = restart_policy_problem();
    p.c[6] = -1; // Bound at N_-1, but the first full X must release it.
    for (bool sieved_lambda_enabled : {false, true}) for (double rho : {0.0, 0.95}) {
        Fixture f(p, 0.125);
        f.parameters.use_sieved_lambda = sieved_lambda_enabled;
        f.parameters.sieved_lambda_rho = rho;
        f.parameters.sieved_lambda_min_drop = 0;
        require(production_k0(f), "first epoch did not select all legal candidates");
        require(f.oracle.mask[6] == HPRLP_XBAR_INTERIOR &&
                hprlp_sieving_free_columns(&f.ws) == 7,
                "first-X release was omitted from N0");
        const auto result = epoch_results(f);
        const bool sieved_bound = sieved_lambda_enabled && rho > 0;
        require(result.sieved_rebuilds == 1 &&
                result.sieved_lambda_estimates == (sieved_bound ? 1 : 0) &&
                f.ws.sieved_lambda_engaged == sieved_bound,
                "k0 admission depended on lambda enablement or metric eligibility");
        f.step(false);
    }
}

void test_restart_candidate_reuse() {
    Problem p = restart_policy_problem();
    for (bool sieved_lambda_enabled : {false, true}) {
        Fixture f(p, 0.125);
        f.parameters.use_sieved_lambda = sieved_lambda_enabled;
        f.parameters.sieved_lambda_rho = 0.95;
        f.parameters.sieved_lambda_min_drop = 0;
        production_k0(f);

        require(epoch_results(f).sieved_rebuilds == 1, "initial sieved build count");
        f.step(false);

        // R loses column 6, C additionally fixes column 0: saving=1/7<40%.
        Vec point(p.n, 1);
        for (int j = 1; j <= 6; ++j) point[j] = 2;
        install_restart_point(f, point, -0.25);
        require(!production_k0(f), "sub-40% candidate gain rebuilt instead of choosing R");
        require(f.oracle.mask[0] == HPRLP_XBAR_INTERIOR &&
                f.oracle.mask[6] == HPRLP_XBAR_INTERIOR,
                "reuse retained an invalid old fixed column or admitted a new one");
        HPRLP_sieved_column_view view{};
        require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                view.unified_support && view.base_columns == 7 &&
                view.delta_columns == 0 &&
                download(view.base_to_original, 7).back() == 6 &&
                epoch_results(f).sieved_rebuilds == 1,
                "legal intersection did not append exactly the newly released column");
        f.step(false);

        // Unified support already contains column 6, so the fixed shift has
        // no delta baseline. Retained anchors change lower→upper→lower.
        for (bool upper : {true, false}) {
            point.assign(p.n, upper ? 3 : 1);
            std::fill_n(point.begin(), 7, 2);
            install_restart_point(f, point, upper ? 0.25 : -0.25);
            require(!production_k0(f), "unchanged support unexpectedly rebuilt");
            require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                    view.unified_support && view.base_columns == 7 &&
                    view.delta_columns == 0 &&
                    epoch_results(f).sieved_rebuilds == 1,
                    "restart duplicated an appended column or rebuilt identical support");
            close(download(view.row_fixed_shift, 1)[0], 25 * (upper ? 3 : 1),
                  "new anchor fixed shift with unified support");
            f.step(false); // Dense oracle immediately consumes refreshed payload.
        }

        // A 3/8=37.5% saving must still preserve the legal cached support.
        point.assign(p.n, 1);
        for (int j = 3; j <= 7; ++j) point[j] = 2;
        install_restart_point(f, point, -0.25);
        require(!production_k0(f), "37.5% gain incorrectly selected the candidate set");
        require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                view.base_columns == 8 && epoch_results(f).sieved_rebuilds == 1,
                "below-40% gain did not reuse/extend cached support");
        f.step(false);

        // R now loses columns 8/9: ten free-column nnz. C fixes 0..3,
        // so saving=4/10=40% exactly and must rebuild the smaller operator.
        point.assign(p.n, 1);
        for (int j = 4; j <= 9; ++j) point[j] = 2;
        install_restart_point(f, point, -0.25);
        require(production_k0(f), "40% equality did not select the candidate set");

        require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                view.unified_support && view.base_columns == 6 &&
                view.delta_columns == 0 &&
                epoch_results(f).sieved_rebuilds == 2,
                "profitable candidate set did not rebuild one canonical support");
        require(f.oracle.mask[0] != HPRLP_XBAR_INTERIOR &&
                f.oracle.mask[1] != HPRLP_XBAR_INTERIOR &&
                f.oracle.mask[7] == HPRLP_XBAR_INTERIOR,
                "rebuilt support violates the new-anchor intersection");
        f.step(false);
    }
}

void test_unified_generic_support() {
    struct ScopedProfile {
        const char *name;
        bool existed;
        std::string previous;
        ScopedProfile(const char *key, const char *value)
            : name(key), existed(std::getenv(key) != nullptr),
              previous(existed ? std::getenv(key) : "") {
            require(setenv(name, value, 1) == 0,
                    "cannot enable unified maintenance counters");
        }
        ~ScopedProfile() {
            if (existed) (void)setenv(name, previous.c_str(), 1);
            else (void)unsetenv(name);
        }
    } profile("HPRLP_PROFILE_SIEVED", "1"),
      profile_start("HPRLP_PROFILE_SIEVED_MIN_ITERATION", "2147483647"),
      profile_schedule("HPRLP_PROFILE_SIEVED_ITERATIONS", "");
    // Keep repeated kernel profiling disabled: it executes extra pairs and
    // refreshes state. Only capture maintenance counters for graph reuse.
    auto capture = [](const auto &action) {
        std::ostringstream output;
        std::ostream formatting(nullptr);
        formatting.copyfmt(std::cout);
        auto *saved = std::cout.rdbuf(output.rdbuf());
        try { action(); }
        catch (...) { std::cout.rdbuf(saved); std::cout.copyfmt(formatting); throw; }
        std::cout.rdbuf(saved);
        std::cout.copyfmt(formatting);
        return output.str();
    };
    Problem p{1, 64};
    p.a.resize(p.n); p.lower.resize(p.n); p.upper.resize(p.n);
    p.c.resize(p.n); p.x0.resize(p.n);
    for (int j = 0; j < p.n; ++j) {
        p.a[j] = 1 + (j % 3) / 4.0;
        p.lower[j] = 1 + (j % 3) / 8.0;
        p.upper[j] = p.lower[j] + 2;
        p.c[j] = (j + 1) / 100.0;
        p.x0[j] = p.lower[j];
    }
    p.a[5] = 0; // Column growth alone must not trigger NNZ-based repacking.
    const std::vector<int> initial{0, 2, 4, 6, 8, 10, 12, 14};
    for (int j : initial) p.x0[j] += 1;
    p.row_lower = p.row_upper = {0}; p.y0 = {-0.25};
    for (bool fused_x : {false, true}) for (bool fused_y : {false, true})
    for (bool sieved_lambda_enabled : {false, true}) {
        Fixture f(p, 0.125, false);
        f.parameters.autotune_verbose = true;
        f.parameters.use_sieved_lambda = sieved_lambda_enabled;
        f.parameters.sieved_lambda_rho = 0.95;
        f.parameters.sieved_lambda_min_drop = 0;
        f.ws.x_backend = fused_x ? HPRLPXBackend::GenericFused : HPRLPXBackend::ScaledCusparse;
        f.ws.y_backend = fused_y ? HPRLPYBackend::GenericFused : HPRLPYBackend::ScaledCusparse;
        // Select the actual sieved pair independently of full-backend tuning.
        f.ws.sieved_backend_autotune_done = true;
        f.ws.sieved_use_fused_x = fused_x;
        f.ws.sieved_use_fused_y = fused_y;
        const auto activation = capture([&] {
            require(production_k0(f), "unified initial k0 did not select C");
        });
        const std::string pair = std::string("sieved backends: x=") +
            (fused_x ? "fused" : "cusparse") + ", y=" + (fused_y ? "fused" : "cusparse");
        require(activation.find(pair) != std::string::npos,
                "unified fixture selected the wrong actual sieved pair: " + activation);
        require(f.ws.sieved_lambda_engaged == sieved_lambda_enabled,
                "unified sieved metric switch was ignored");

        auto support = initial;
        auto check_view = [&](int appends, int repacks, long long repack_nnz) {
            HPRLP_sieved_column_view view{};
            require(hprlp_get_sieved_column_view(&f.ws, &view) && view.unified_support &&
                    view.base_columns == static_cast<int>(support.size()) &&
                    view.delta_columns == 0 && !view.delta_A && !view.delta_AT &&
                    !view.delta_to_original && view.unified_appends == appends &&
                    view.unified_repacks == repacks &&
                    view.unified_nnz_at_repack == repack_nnz &&
                    view.unified_column_capacity >= view.base_columns,
                    "unified diagnostics retained delta or violated append/repack policy");
            require(download(view.base_to_original, view.base_columns) == support,
                    "unified support order changed before repack or was not canonical afterwards");
            require(view.A && view.AT && view.A->rowPtr && view.AT->rowPtr &&
                    !view.A->rowPtr64 && !view.AT->rowPtr64 &&
                    view.A->row == p.m && view.A->col == view.base_columns &&
                    view.AT->row == view.base_columns && view.AT->col == p.m,
                    "unified borrowed matrices have inconsistent dimensions or widths");
            const auto lower = download(view.lower, view.base_columns);
            const auto upper = download(view.upper, view.base_columns);
            const auto objective = download(view.objective, view.base_columns);
            const auto xbar = download(view.x_bar, view.base_columns);
            int nnz = 0;
            Real fixed_shift = 0;
            for (int j = 0; j < p.n; ++j)
                if (f.oracle.mask[j] != HPRLP_XBAR_INTERIOR)
                    fixed_shift += Real(p.a[j]) * f.oracle.x0[j];
            close(download(view.row_fixed_shift, 1)[0], fixed_shift,
                  "unified shift retained a released-column baseline or stale anchor");
            for (int k = 0; k < view.base_columns; ++k) {
                const int j = support[k];
                close(lower[k], p.lower[j], "unified lower payload");
                close(upper[k], p.upper[j], "unified upper payload");
                close(objective[k], p.c[j], "unified objective payload");
                close(xbar[k], f.oracle.xbar[j], "unified sieved Xbar payload");
                nnz += p.a[j] != 0;
            }
            require(view.A->numElements == nnz && view.AT->numElements == nnz,
                    "unified operators contain the wrong NNZ count");
            const auto at_rows = download(view.AT->rowPtr, view.base_columns + 1);
            const auto at_cols = download(view.AT->colIndex, nnz);
            const auto at_values = download(view.AT->value, nnz);
            const auto a_rows = download(view.A->rowPtr, p.m + 1);
            const auto a_cols = download(view.A->colIndex, nnz);
            const auto a_values = download(view.A->value, nnz);
            require(at_rows.front() == 0 && at_rows.back() == nnz &&
                    a_rows == std::vector<int>({0, nnz}),
                    "unified CSR offsets do not bound the selected operator");
            Vec from_a(view.base_columns, 0);
            for (int k = 0; k < nnz; ++k) {
                require(a_cols[k] >= 0 && a_cols[k] < view.base_columns,
                        "unified A uses an invalid sieved column");
                from_a[a_cols[k]] += a_values[k];
            }
            for (int k = 0; k < view.base_columns; ++k) {
                Real from_at = 0;
                require(at_rows[k] <= at_rows[k + 1] && at_rows[k + 1] <= nnz,
                        "unified AT has invalid append offsets");
                for (int q = at_rows[k]; q < at_rows[k + 1]; ++q) {
                    require(at_cols[q] == 0, "unified AT uses an invalid full row");
                    from_at += at_values[q];
                }
                close(static_cast<double>(from_a[k]), p.a[support[k]], "unified A coefficient");
                close(static_cast<double>(from_at), p.a[support[k]], "unified AT coefficient");
            }
            require(epoch_results(f).sieved_rebuilds == 1,
                    "unified append/repack unexpectedly rebuilt the epoch base");
        };
        auto graph_captures = [&] {
            const auto text = capture([&] { hprlp_print_sieved_matrix_profile(&f.ws); });
            const std::string prefix = "graph_capture: calls=";
            const auto pos = text.find(prefix);
            require(pos != std::string::npos, "missing unified graph maintenance counter");
            return std::stoi(text.substr(pos + prefix.size()));
        };
        check_view(0, 0, 8);
        f.step(false);
        require(graph_captures() == 1, "unified initial graph was not captured exactly once");
        const auto initial_mask = f.oracle.mask;
        f.step(true); // A normal observation must refresh the unified payload.
        require(f.oracle.mask == initial_mask, "unified normal setup unexpectedly released a column");
        f.step(false);
        require(graph_captures() == 1, "unchanged normal pair discarded the unified graph");

        int appends = 0;
        for (int released : {5, 3, 1}) {
            support.push_back(released);
            Vec point(p.lower.begin(), p.lower.end());
            for (int j : support) point[j] += 1;
            install_restart_point(f, point, -0.25);
            require(!production_k0(f), "pure unified release selected new fixed candidates");
            ++appends;
            const bool repacked = released == 1;
            if (repacked) std::sort(support.begin(), support.end());
            check_view(appends, repacked ? 1 : 0, repacked ? 10 : 8);
            f.step(false); // Consume appended/repacked data through a new graph.
            require(graph_captures() == appends + 1,
                    "unified support change did not invalidate exactly one sieved graph");
        }
        // Same support across restart: no payload ordering changes, no delta,
        // no repack. Refresh nonzero anchors and immediately reuse the graph.
        for (bool upper : {true, false}) {
            Vec point(upper ? p.upper.begin() : p.lower.begin(),
                      upper ? p.upper.end() : p.lower.end());
            for (int j : support) point[j] = p.lower[j] + 1;
            install_restart_point(f, point, upper ? 1 : -0.25);
            require(!production_k0(f), "same unified support incorrectly selected C");
            check_view(3, 1, 10);
            f.step(false);
            require(graph_captures() == 4, "same-support restart discarded the unified graph");
        }
    }
}

void test_unified_empty_support_growth() {
    Problem p{1, 32};
    p.a.assign(p.n, 1); p.lower.assign(p.n, 1); p.upper.assign(p.n, 3);
    p.c.assign(p.n, 0); p.x0.assign(p.n, 1);
    p.row_lower = p.row_upper = {0}; p.y0 = {-0.25};
    for (bool fused : {false, true}) {
        Fixture f(p, 0.125, false);
        f.parameters.use_sieved_lambda = false;
        f.ws.x_backend = fused ? HPRLPXBackend::GenericFused : HPRLPXBackend::ScaledCusparse;
        f.ws.y_backend = fused ? HPRLPYBackend::GenericFused : HPRLPYBackend::ScaledCusparse;
        f.ws.sieved_use_fused_x = f.ws.sieved_use_fused_y = fused;
        require(production_k0(f), "empty-support first epoch did not select C");
        require(hprlp_sieving_free_columns(&f.ws) == 0 &&
                epoch_results(f).sieved_rebuilds == 1,
                "empty-support fixture did not build an actually empty operator");
        f.step(false);
        Vec point(p.n, 1); point[7] = 2;
        install_restart_point(f, point, -0.25);
        require(!production_k0(f), "empty-support release selected a new fixed set");
        HPRLP_sieved_column_view view{};
        require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                view.unified_support && view.base_columns == 1 && view.delta_columns == 0 &&
                view.unified_appends == 1 && view.unified_repacks == 1 &&
                view.unified_nnz_at_repack == 1 && view.AT->numElements == 1 &&
                download(view.base_to_original, 1)[0] == 7 &&
                epoch_results(f).sieved_rebuilds == 1,
                "first nonzero append failed to bootstrap an empty unified operator");
        close(download(view.row_fixed_shift, 1)[0], 31,
              "empty-support append retained the released fixed contribution");
        f.step(false);
        f.step(true);
        f.step(false);
    }
}

void test_unified_empty_row_transition() {
    struct Environment {
        const char *name;
        bool existed;
        std::string old;
        Environment(const char *key, const char *value)
            : name(key), existed(std::getenv(key) != nullptr),
              old(existed ? std::getenv(key) : "") {
            require(setenv(name, value, 1) == 0, "cannot configure empty-row fixture");
        }
        ~Environment() {
            if (existed) (void)setenv(name, old.c_str(), 1);
            else (void)unsetenv(name);
        }
    } profile("HPRLP_PROFILE_SIEVED", "0"),
      defer("HPRLP_DEFER_SIEVED_EMPTY_ROWS_TO_CHECK", "1");
    Problem p{16, 64};
    p.a.assign(p.m * p.n, 0);
    for (int j = 0; j < p.n; ++j) p.a[j] = 1;
    p.a[p.n + 3] = 2; // This row becomes nonempty only when column 3 is released.
    for (int i = 2; i < p.m; ++i) p.a[i * p.n + 63] = (i + 1) / 8.0;
    p.lower.assign(p.n, 1); p.upper.assign(p.n, 3);
    p.c.assign(p.n, 0); p.x0.assign(p.n, 1);
    for (int j = 0; j < 24; j += 2) p.x0[j] = 2;
    p.row_lower.assign(p.m, 0); p.row_upper.assign(p.m, 0);
    p.y0.assign(p.m, -0.25);
    for (bool nonempty_cusparse : {false, true}) for (bool fused_x : {false, true}) {
        Environment nonempty("HPRLP_USE_SIEVED_NONEMPTY_CUSPARSE",
                             nonempty_cusparse ? "1" : "0");
        Fixture f(p, 0.125, false);
        hprlp_free_pair_observation(&f.ws);
        require(!f.ws.pair_observation, "empty-row fixture accidentally materializes every pair");
        f.parameters.use_sieved_lambda = false;
        f.ws.x_backend = fused_x ? HPRLPXBackend::GenericFused : HPRLPXBackend::ScaledCusparse;
        f.ws.y_backend = HPRLPYBackend::ScaledCusparse;
        f.ws.sieved_use_fused_x = fused_x; f.ws.sieved_use_fused_y = false;
        require(production_k0(f), "empty-row initial epoch did not select C");
        auto check_view = [&](bool appended) {
            HPRLP_sieved_column_view view{};
            require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                    view.unified_support && view.delta_columns == 0 &&
                    view.base_columns == (appended ? 13 : 12) &&
                    view.AT->numElements == (appended ? 14 : 12) &&
                    view.unified_appends == (appended ? 1 : 0) &&
                    view.unified_repacks == 0 && view.unified_nnz_at_repack == 12 &&
                    view.uses_nonempty_cusparse_y == nonempty_cusparse &&
                    view.defers_empty_rows == !nonempty_cusparse &&
                    view.nonempty_rows == (nonempty_cusparse ? (appended ? 2 : 1) : 0),
                    "empty-row transition lost its actual nonempty/deferred path or rebuilt support");
            const auto rows = download(view.A->rowPtr, p.m + 1);
            require(rows[1] == (appended ? 13 : 12) &&
                    rows[2] - rows[1] == (appended ? 1 : 0),
                    "append did not change the expected empty A row into a nonempty row");
            const auto shift = download(view.row_fixed_shift, p.m);
            for (int i = 0; i < p.m; ++i) {
                Real expected = 0;
                for (int j = 0; j < p.n; ++j)
                    if (f.oracle.mask[j] != HPRLP_XBAR_INTERIOR)
                        expected += Real(p.a[i * p.n + j]) * f.oracle.x0[j];
                close(shift[i], expected, "empty-row transition fixed contribution");
            }
            require(epoch_results(f).sieved_rebuilds == 1,
                    "empty-row transition fell back to a full sieved rebuild");
        };
        auto sieved = [&](int count) {
            require(hprlp_launch_sieved_matrix_iterations(&f.ws, f.total, 0, count) == count,
                    "empty-row graph returned the wrong pair count");
            for (int k = 0; k < count; ++k) {
                f.oracle.primal(false); f.oracle.dual_and_halpern(f.lambda); ++f.total;
            }
            // This is the production observation boundary for deferred Y,
            // not a per-pair observer that could bypass the empty-row path.
            hprlp_flush_sieved_matrix_state(&f.ws);
            f.compare_pair(false);
        };
        check_view(false);
        sieved(HPRLP_NORMAL_GRAPH_BATCH_SIZE);
        Vec point = p.x0; point[3] = 2;
        install_restart_point(f, point, -0.25);
        require(!production_k0(f), "empty-row release unexpectedly selected new fixed columns");
        check_view(true);
        sieved(1);
        sieved(HPRLP_NORMAL_GRAPH_BATCH_SIZE);
        f.step(true);
        check_view(true);
        sieved(HPRLP_NORMAL_GRAPH_BATCH_SIZE);
    }
}

void test_post_x_dictionary_scaled_y_restart() {
    struct ScopedProfile {
        const char *name;
        bool existed;
        std::string old;
        ScopedProfile(const char *key, const char *value)
            : name(key), existed(std::getenv(key) != nullptr),
              old(existed ? std::getenv(key) : "") {
            require(setenv(name, value, 1) == 0,
                    "cannot enable maintenance counters");
        }
        ~ScopedProfile() {
            if (existed) (void)setenv(name, old.c_str(), 1);
            else (void)unsetenv(name);
        }
    } profile("HPRLP_PROFILE_SIEVED", "1"),
      profile_start("HPRLP_PROFILE_SIEVED_MIN_ITERATION", "2147483647"),
      profile_schedule("HPRLP_PROFILE_SIEVED_ITERATIONS", "");
    // Only maintenance counters are needed; repeated profiler timings would
    // perform extra state refreshes and conceal the cache bug under test.
    auto capture = [](const auto &action) {
        std::ostringstream output;
        std::ostream formatting(nullptr);
        formatting.copyfmt(std::cout);
        auto *saved = std::cout.rdbuf(output.rdbuf());
        try { action(); }
        catch (...) { std::cout.rdbuf(saved); std::cout.copyfmt(formatting); throw; }
        std::cout.rdbuf(saved);
        std::cout.copyfmt(formatting);
        return output.str();
    };
    Problem p = restart_policy_problem();
    p.a.assign(p.n, 2); // Eligible PackedU32 dictionary with a nonunit norm.
    for (bool sieved_lambda_enabled : {false, true}) {
        Fixture f(p, 0.125, false);
        prepare_unit_operators(&f.ws, &f.scale);
        require(f.ws.dictionary_operator_x_ready &&
                f.ws.packed_dictionary_storage == HPRLPPackedDictionaryStorage::PackedU32 &&
                f.ws.AT_dictionary_packed_u32 && f.ws.unit_scaled_y &&
                f.ws.inverse_row_norm && f.ws.inverse_col_norm,
                "production-k0 mixed backend lacks certified operators");
        f.ws.x_backend = HPRLPXBackend::PackedDictionary;
        f.ws.y_backend = HPRLPYBackend::ScaledCusparse;
        f.parameters.autotune_verbose = true;
        f.parameters.use_sieved_lambda = sieved_lambda_enabled;
        f.parameters.sieved_lambda_rho = 0.95;
        f.parameters.sieved_lambda_min_drop = 0;
        const auto activation = capture([&] {
            require(production_k0(f), "first mixed-backend k0 did not select C");
        });
        require(f.ws.sieved_lambda_engaged == sieved_lambda_enabled,
                "mixed-backend ON fixture did not engage its initial metric");
        if (sieved_lambda_enabled) {
            const auto results = epoch_results(f);
            require(results.sieved_lambda_valid, "mixed-backend raw metric is invalid");
            close(results.sieved_lambda, 24, "mixed-backend raw sieved eigenvalue", 2e-10L);
        }
        require(activation.find("sieved backends: x=packed-dictionary, y=cusparse") !=
                    std::string::npos,
                "production-k0 fixture did not select the required mixed sieved backend: " + activation);
        auto check_cache = [&] {
            CUDA_CHECK(cudaStreamSynchronize(f.ws.stream));
            const auto actual = download(f.ws.unit_scaled_y, p.m);
            const auto y = download(f.ws.y, p.m);
            const auto inverse = download(f.ws.inverse_row_norm, p.m);
            for (int i = 0; i < p.m; ++i)
                close(actual[i], Real(y[i]) * inverse[i],
                      "production k0 mixed-backend scaled Y");
        };
        // Sieved lambda ON builds before k0's Y and therefore must refresh in its
        // post-Y sync. Sieved lambda OFF first builds afterwards in activate(); its
        // first graph capture initializes scaled Y before consuming it.
        if (sieved_lambda_enabled) check_cache();
        HPRLP_sieved_column_view view{};
        require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                !view.unified_support && view.base_columns == 6 && view.delta_columns == 0,
                "initial mixed-backend sieved support mismatch");
        close(download(view.row_fixed_shift, 1)[0], 52,
              "mixed-backend nonzero lower-anchor shift");
        f.step(false); // Capture and consume the graph immediately after k0.
        check_cache();
        const auto first_profile = capture([&] { hprlp_print_sieved_matrix_profile(&f.ws); });
        require(first_profile.find("graph_capture: calls=1 ") != std::string::npos,
                "mixed-backend initial sieved graph was not captured once: " + first_profile);

        // Release one old fixed coordinate, capture the extended graph, then
        // retain that existing delta and graph across both bound-side changes.
        Vec released(p.n, 1);
        std::fill_n(released.begin(), 7, 2);
        install_restart_point(f, released, -0.25);
        require(!production_k0(f), "mixed-backend release unexpectedly rebuilt C");
        require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                !view.unified_support && view.base_columns == 6 && view.delta_columns == 1 &&
                download(view.delta_to_original, 1)[0] == 6 &&
                epoch_results(f).sieved_rebuilds == 1,
                "mixed-backend release did not extend the original base");
        f.step(false);
        const auto extended_profile = capture([&] { hprlp_print_sieved_matrix_profile(&f.ws); });
        require(extended_profile.find("graph_capture: calls=2 ") != std::string::npos,
                "mixed-backend extended graph was not captured: " + extended_profile);

        for (bool upper : {true, false}) {
            Vec point(p.n, upper ? 3 : 1);
            std::fill_n(point.begin(), 7, 2);
            install_restart_point(f, point, upper ? 0.25 : -0.25);
            const auto stale_cache = download(f.ws.unit_scaled_y, p.m);
            require(!production_k0(f), "identical mixed-backend support selected a rebuild");
            require(f.ws.x_backend == HPRLPXBackend::PackedDictionary &&
                    f.ws.y_backend == HPRLPYBackend::ScaledCusparse &&
                    epoch_results(f).sieved_rebuilds == 1,
                    "mixed-backend restart rebuilt support or changed the selected backend");
            check_cache();
            require(std::abs(download(f.ws.unit_scaled_y, 1)[0] - stale_cache[0]) > 1e-8,
                    "mixed-backend k0 did not distinguish a stale scaled-Y cache");
            require(hprlp_get_sieved_column_view(&f.ws, &view) &&
                    !view.unified_support && view.base_columns == 6 && view.delta_columns == 1 &&
                    download(view.delta_to_original, 1)[0] == 6,
                    "mixed-backend restart altered the retained support");
            close(download(view.row_fixed_shift, 1)[0], 2 * (25 * (upper ? 3 : 1) + 1),
                  "mixed-backend refreshed nonzero restart anchor");
            f.step(false); // The same graph must consume the refreshed X/Y.
            check_cache();
            const auto reused_profile = capture([&] { hprlp_print_sieved_matrix_profile(&f.ws); });
            require(reused_profile.find("graph_capture: calls=2 ") != std::string::npos,
                    "mixed-backend restart did not reuse its captured graph: " + reused_profile);
        }
    }
}

void test_post_x_wide_candidate_nnz() {
    Problem p{2, 40};
    p.a.assign(p.m * p.n, 0);
    for (int j = 0; j < p.n; ++j) p.a[j] = 1;
    for (int j = 0; j < 4; ++j) p.a[p.n + j] = 1;
    p.lower.assign(p.n, 1); p.upper.assign(p.n, 3);
    p.c.assign(p.n, 0); p.x0.assign(p.n, 1);
    std::fill_n(p.x0.begin(), 8, 2);
    p.row_lower = p.row_upper = {0, 0}; p.y0 = {-0.25, -0.25};
    Fixture f(p, 0.125, true, true);
    f.parameters.use_sieved_lambda = false;
    require(f.ws.AT->rowPtr64 && !f.ws.AT->rowPtr,
            "wide k0 fixture would take the 32-bit candidate-count branch");
    require(production_k0(f), "initial wide k0 did not choose nonempty C");
    require(hprlp_sieving_free_columns(&f.ws) == 8 &&
            std::count(f.oracle.mask.begin(), f.oracle.mask.end(),
                       HPRLP_XBAR_AT_LOWER) == 32,
            "wide initial count/select lost finite-bound candidates");
    require(epoch_results(f).sieved_rebuilds == 1, "wide initial build count");
    HPRLP_sieved_column_view initial_view{};
    require(hprlp_get_sieved_column_view(&f.ws, &initial_view) &&
            !initial_view.unified_support && initial_view.AT->rowPtr &&
            !initial_view.AT->rowPtr64,
            "wide source entered unified support after narrowing its selected CSR");
    f.step(false);

    // Old free columns 0..7 contain 12 nnz. Fixing the two one-nnz columns
    // 4/5 saves only 2/12<40%, although the column fraction is 2/8=25%.
    // This distinguishes NNZ-weighted selection from counting columns.
    Vec point(p.n, 1);
    std::fill_n(point.begin(), 8, 2);
    point[4] = point[5] = 1;
    install_restart_point(f, point, -0.25);
    require(!production_k0(f), "wide 2/12 gain incorrectly chose C");
    require(f.oracle.mask[4] == HPRLP_XBAR_INTERIOR &&
            f.oracle.mask[5] == HPRLP_XBAR_INTERIOR &&
            hprlp_sieving_free_columns(&f.ws) == 8 &&
            epoch_results(f).sieved_rebuilds == 1,
            "wide sub-threshold reuse changed the legal old support");
    f.step(false);

    // Columns 6 and 0 contribute three more nnz: 5/12 exceeds 40%.
    point[6] = point[0] = 1;
    install_restart_point(f, point, -0.25);
    require(production_k0(f), "wide 5/12 gain failed to choose C");
    require(f.oracle.mask[0] == HPRLP_XBAR_AT_LOWER &&
            f.oracle.mask[4] == HPRLP_XBAR_AT_LOWER &&
            f.oracle.mask[5] == HPRLP_XBAR_AT_LOWER &&
            f.oracle.mask[6] == HPRLP_XBAR_AT_LOWER &&
            hprlp_sieving_free_columns(&f.ws) == 4,
            "wide NNZ selection did not admit exactly the four new candidates");
    require(hprlp_sieved_matrix_active(&f.ws),
            "wide sieved-lambda-OFF epoch did not admit its support at k0");
    HPRLP_sieved_column_view view{};
    require(epoch_results(f).sieved_rebuilds == 2 &&
            hprlp_get_sieved_column_view(&f.ws, &view) &&
            !view.unified_support && view.base_columns == 4 && view.delta_columns == 0 &&
            view.AT->numElements == 7,
            "wide selected support rebuilt incorrect columns or nnz");
    f.step(false);
}

void test_restart_delta_refresh_immediate_rebase() {
    // Maintenance profiling synchronizes before workspace destruction and
    // would hide the borrowed-delta lifetime error exercised here.
    struct ProfileOff {
        bool existed = std::getenv("HPRLP_PROFILE_SIEVED") != nullptr;
        std::string previous = existed ? std::getenv("HPRLP_PROFILE_SIEVED") : "";
        ProfileOff() {
            require(setenv("HPRLP_PROFILE_SIEVED", "0", 1) == 0,
                    "cannot disable synchronization-producing maintenance profile");
        }
        ~ProfileOff() {
            if (existed) (void)setenv("HPRLP_PROFILE_SIEVED", previous.c_str(), 1);
            else (void)unsetenv("HPRLP_PROFILE_SIEVED");
        }
    } profile_off;
    constexpr int base_count = 6, delta_count = 128;
    constexpr int free_count = base_count + delta_count;
    // A large fixed region keeps the fixed-values write nontrivial while the
    // sieved base/delta remain small. This increases the old race's exposure;
    // it is not a deterministic promise that an uninstrumented old build fails.
    Problem p{1, 262144};
    p.a.assign(p.n, 2); p.lower.assign(p.n, 1); p.upper.assign(p.n, 3);
    p.c.assign(p.n, 0); p.x0.assign(p.n, 1);
    std::fill_n(p.x0.begin(), base_count, 2);
    p.row_lower = p.row_upper = {0}; p.y0 = {-0.25};
    for (bool upper : {true, false}) {
        Fixture f(p, 0.125, false);
        prepare_unit_operators(&f.ws, &f.scale);
        require(f.ws.dictionary_operator_x_ready && f.ws.dictionary_operator_y_ready &&
                f.ws.unit_scaled_y && f.ws.unit_scaled_x_hat &&
                f.ws.packed_dictionary_storage == HPRLPPackedDictionaryStorage::PackedU32 &&
                f.ws.A_packed_dictionary_storage == HPRLPPackedDictionaryStorage::PackedU32 &&
                f.ws.AT_dictionary_packed_u32 && f.ws.A_dictionary_packed_u32,
                "async-rebase fixture lacks certified dictionary operators");
        f.ws.x_backend = HPRLPXBackend::PackedDictionary;
        f.ws.y_backend = HPRLPYBackend::PackedDictionary;
        f.parameters.autotune_verbose = true;
        f.parameters.use_sieved_lambda = true;
        f.parameters.sieved_lambda_rho = 0.95;
        f.parameters.sieved_lambda_min_drop = 0;
        std::ostringstream activation;
        auto *saved_output = std::cout.rdbuf(activation.rdbuf());
        try { require(production_k0(f), "async-rebase initial support was not C"); }
        catch (...) { std::cout.rdbuf(saved_output); throw; }
        std::cout.rdbuf(saved_output);
        require(activation.str().find("sieved backends: x=packed-dictionary, y=packed-dictionary") !=
                    std::string::npos && f.ws.sieved_lambda_engaged,
                "async-rebase fixture did not select packed sieved X and sieved metric");

        int device = 0;
        cudaMemPool_t pool = nullptr;
        std::uint64_t pool_before = 0, pool_after = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetMemPool(&pool, device));
        CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &pool_before));
        Vec released(p.n, 1);
        std::fill_n(released.begin(), free_count, 2);
        install_restart_point(f, released, -0.25);
        require(!production_k0(f), "async-rebase release selected a new candidate base");
        HPRLP_sieved_column_view delta_view{};
        require(hprlp_get_sieved_column_view(&f.ws, &delta_view) &&
                !delta_view.unified_support &&
                delta_view.base_columns == base_count &&
                delta_view.delta_columns == delta_count &&
                delta_view.AT->numElements == base_count &&
                delta_view.delta_AT->numElements == delta_count &&
                epoch_results(f).sieved_rebuilds == 1,
                "async-rebase fixture did not retain its original base plus delta");
        CUDA_CHECK(cudaStreamSynchronize(f.ws.stream));
        CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &pool_after));
        // extend_sieved_delta_workspace selects cudaMallocAsync for the
        // paired packed-dictionary X/Y backend (X alone is insufficient).
        // Pool growth additionally
        // verifies that this fixture really allocated live stream-ordered data.
        require(pool_after > pool_before, "delta did not allocate from the CUDA memory pool");
        const auto indices = download(delta_view.delta_to_original, delta_count);
        for (int j = 0; j < delta_count; ++j)
            require(indices[j] == base_count + j, "async delta contains an incorrect column");
        f.step(false); // Captures an existing delta graph and accrues its work.
        const long long rebuild_work = 2LL * delta_view.AT->numElements + p.m + base_count;
        const long long accrued_work = 2LL * delta_view.delta_AT->numElements + delta_count;
        require(accrued_work >= rebuild_work,
                "one sieved pair did not reach the original adaptive-rebase gate");

        const auto old_mask = f.oracle.mask;
        const int *old_base = delta_view.base_to_original;
        const int *old_delta = delta_view.delta_to_original;
        Vec point(p.n, upper ? 3 : 1);
        std::fill_n(point.begin(), free_count, 2);
        install_restart_point(f, point, upper ? 0.25 : -0.25);
        f.ws.iteration_lambda = f.lambda = f.global;
        f.ws.sieved_lambda_engaged = false;
        upload_halpern_iter_params_if_needed(&f.ws);
        hprlp_prepare_sieving_epoch(&f.ws);
        f.oracle.primal(true);
        for (int j = 0; j < p.n; ++j)
            require((old_mask[j] == HPRLP_XBAR_INTERIOR) ==
                    (f.oracle.mask[j] == HPRLP_XBAR_INTERIOR),
                    "rebase fixture changed candidate support instead of only its anchor");
        update_zx_check_gpu(&f.ws);

        // Critical window: finish retains the old delta and refreshes its
        // baseline contribution; mode immediately destroys it for work-based
        // rebasing. Between these calls, only host metadata is inspected. Do
        // not add profile output, downloads, events, or stream synchronization.
        hprlp_sieving_finish_epoch_after_x(&f.ws);
        HPRLP_sieved_column_view retained{};
        const bool retained_ok = hprlp_get_sieved_column_view(&f.ws, &retained) &&
            retained.base_columns == base_count && retained.delta_columns == delta_count &&
            retained.base_to_original == old_base && retained.delta_to_original == old_delta;
        HPRLP_residuals residual{};
        residual.is_updated = true;
        hprlp_update_sieved_matrix_mode(&f.ws, &f.lp, &f.scale, &f.parameters,
                                        &residual, f.total, true, false);
        require(retained_ok, "k0 rebuilt candidates before reaching the rebase window");
        HPRLP_sieved_column_view rebased{};
        require(hprlp_get_sieved_column_view(&f.ws, &rebased) &&
                rebased.base_columns == free_count && rebased.delta_columns == 0 &&
                epoch_results(f).sieved_rebuilds == 2,
                "the same k0 checkpoint did not immediately rebase its retained delta");
        require(hprlp_update_epoch_sieved_lambda(&f.ws, &f.parameters, &residual,
                                               f.total, true) && f.ws.sieved_lambda_engaged,
                "rebased k0 metric did not engage before Y");
        f.lambda = f.ws.iteration_lambda;
        close(f.lambda, hprlp_blend_sieved_lambda_estimate(
            4.0 * free_count, f.global, f.parameters.sieved_lambda_rho),
            "rebased k0 numerical metric", 2e-10L);
        upload_halpern_iter_params_if_needed(&f.ws);
        update_y_check_gpu(&f.ws);
        advance_halpern_factors(&f.ws);
        hprlp_sync_sieved_matrix_state_from_full(&f.ws);
        f.oracle.dual_and_halpern(f.lambda);
        ++f.total;
        f.compare_pair(true);
        close(download(rebased.row_fixed_shift, 1)[0],
              2.0 * (p.n - free_count) * (upper ? 3 : 1),
              "rebase retained a stale bound-side or delta-baseline contribution");
        f.step(false); // Immediately consume the rebuilt graph and Y cache.
        const auto y = download(f.ws.y, 1);
        const auto inverse = download(f.ws.inverse_row_norm, 1);
        close(download(f.ws.unit_scaled_y, 1)[0], Real(y[0]) * inverse[0],
              "rebased sieved scaled-Y cache");
    }
}

void test_selector_failures() {
    double result = 0;
    for (double rho : {-0.1, 1.0, 1.1, inf,
                       std::numeric_limits<double>::quiet_NaN()}) {
        require(!hprlp_sieving_metric_select_lambda(4, 1, rho, 0, &result) &&
                std::isnan(result), "invalid rho accepted");
    }
    require(!hprlp_sieving_metric_select_lambda(4, 5, 0.2, 0, &result),
            "sieved bound above global accepted");
    require(!hprlp_sieving_metric_select_lambda(4, 1, 0.2, 5, &result),
            "previous above global accepted");
    require(hprlp_sieving_metric_select_lambda(4, 0, 0, 0, &result) && result == 4,
            "rho=0 must select global metric exactly");
    require(hprlp_sieving_metric_select_lambda(4, 1, 0.8, 3, &result) && result == 3,
            "previous larger admissible metric must be retained");
    for (double rho : {0.1, 0.9}) {
        require(hprlp_sieving_metric_select_lambda(101, 20, rho, 0, &result),
                "asymmetric valid rho rejected");
        const Real expected = (1 - Real(rho)) * 101 + Real(rho) * 20;
        require(Real(result) >= expected && result <= 101,
                "asymmetric rho underestimated its certified blend");
        close(result, rho == 0.1 ? 92.9L : 28.1L, "asymmetric sieved-spectrum-weight rho", 2e-14L);
    }
    const double near_one = std::nextafter(1.0, 0.0);
    double previous = 0;
    for (double bound : {0.0, 1.0, 2.0, 4.0}) {
        require(hprlp_sieving_metric_select_lambda(4, bound, near_one, previous, &result),
                "rho immediately below one rejected");
        const Real lower = (1 - Real(near_one)) * 4 + Real(near_one) * bound;
        require(std::isfinite(result) && result > 0 && Real(result) >= lower &&
                result >= previous && result <= 4, "near-one certificate interval/monotonicity");
        previous = result;
        require(hprlp_sieving_metric_select_lambda(4, bound, near_one, previous, &result) &&
                result == previous, "unchanged bound changed the selected near-one metric");
    }
}

struct MetricMatrix {
    sparseMatrix matrix{};
    std::vector<void *> allocations;
    template <class T> T *copy(const std::vector<T> &v) {
        if (v.empty()) return nullptr;
        T *pointer = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&pointer), v.size() * sizeof(T)));
        allocations.push_back(pointer);
        CUDA_CHECK(cudaMemcpy(pointer, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return pointer;
    }
    MetricMatrix(int rows, int cols, const std::vector<double> &dense,
                 bool wide_offsets, bool wide_indices) {
        std::vector<int> offsets{0}, indices;
        std::vector<double> values;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) if (dense[i * cols + j] != 0) {
                indices.push_back(j); values.push_back(dense[i * cols + j]);
            }
            offsets.push_back(static_cast<int>(values.size()));
        }
        matrix.row = rows; matrix.col = cols; matrix.numElements = values.size();
        matrix.value = copy(values);
        if (wide_offsets)
            matrix.rowPtr64 = copy(std::vector<std::int64_t>(offsets.begin(), offsets.end()));
        else matrix.rowPtr = copy(offsets);
        if (wide_indices)
            matrix.colIndex64 = copy(std::vector<std::int64_t>(indices.begin(), indices.end()));
        else matrix.colIndex = copy(indices);
    }
    ~MetricMatrix() { for (void *p : allocations) cudaFree(p); }
    MetricMatrix(const MetricMatrix &) = delete;
    MetricMatrix &operator=(const MetricMatrix &) = delete;
};
void test_metric_widths_and_failures() {
    Problem p{2, 3};
    p.a = {1, -2, 0, 0, 0.25, 4};
    const std::vector<std::uint8_t> mask{HPRLP_XBAR_AT_LOWER,
                                       HPRLP_XBAR_INTERIOR, HPRLP_XBAR_AT_UPPER};
    for (int format = 0; format != 3; ++format) {
        for (bool zero : {false, true}) {
            Problem current = p;
            if (zero) std::fill(current.a.begin(), current.a.end(), 0);
            std::vector<double> transpose(current.a.size());
            for (int i = 0; i < p.m; ++i) for (int j = 0; j < p.n; ++j)
                transpose[j * p.m + i] = current.a[i * p.n + j];
            MetricMatrix a(p.m, p.n, current.a, format > 0, format > 1);
            MetricMatrix at(p.n, p.m, transpose, format > 0, format > 1);
            HPRLP_workspace_gpu ws{};
            ws.m = p.m; ws.n = p.n; ws.A = &a.matrix; ws.AT = &at.matrix;
            CUDA_CHECK(cudaStreamCreate(&ws.stream));
            auto *device_mask = a.copy(mask);
            auto *metric = hprlp_sieving_metric_create(&ws);
            require(metric != nullptr, "metric width setup failed");
            check_bound(hprlp_sieving_metric_global_bound(metric, &ws),
                        zero ? 1 : dense_bound(current, nullptr), "wide/zero global bound");
            check_bound(hprlp_sieving_metric_masked_bound(metric, &ws, device_mask),
                        dense_bound(current, &mask), "wide/zero masked bound");
            std::vector<std::uint8_t> invalid(p.n, 0);
            CUDA_CHECK(cudaMemcpy(device_mask, invalid.data(), p.n, cudaMemcpyHostToDevice));
            require(std::isnan(hprlp_sieving_metric_masked_bound(metric, &ws, device_mask)) &&
                    std::strlen(hprlp_sieving_metric_error(metric)) != 0,
                    "invalid mask must fail closed even for an all-zero matrix");
            CUDA_CHECK(cudaMemcpy(device_mask, mask.data(), p.n, cudaMemcpyHostToDevice));
            check_bound(hprlp_sieving_metric_masked_bound(metric, &ws, device_mask),
                        dense_bound(current, &mask), "recovery after rejected mask");
            hprlp_sieving_metric_destroy(metric);
            CUDA_CHECK(cudaStreamDestroy(ws.stream));
        }
    }
    // Nonfinite coefficients cannot be certified. Check NaN and infinity
    // explicitly rather than letting a comparison accidentally accept NaN.
    for (double bad : {inf, std::numeric_limits<double>::quiet_NaN()}) {
        MetricMatrix a(1, 1, {bad}, false, false), at(1, 1, {bad}, false, false);
        HPRLP_workspace_gpu ws{};
        ws.m = 1; ws.n = 1; ws.A = &a.matrix; ws.AT = &at.matrix;
        CUDA_CHECK(cudaStreamCreate(&ws.stream));
        auto *metric = hprlp_sieving_metric_create(&ws);
        require(metric != nullptr, "nonfinite value test setup");
        require(std::isnan(hprlp_sieving_metric_global_bound(metric, &ws)) &&
                std::strlen(hprlp_sieving_metric_error(metric)) != 0,
                "nonfinite coefficient received finite certificate");
        hprlp_sieving_metric_destroy(metric);
        CUDA_CHECK(cudaStreamDestroy(ws.stream));
    }
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "sieving_epoch_gpu_test: SKIP (no usable CUDA device)\n";
        return 77;
    }
    try {
        test_selector_failures();
        // Set the profiler's cached schedule before any sieved fixture runs.
        test_packed_dictionary_scaled_y_sync();
        test_fast_full_mask_tracking();
        test_numerical_epoch_metric();
        test_post_x_initial_metric();
        test_restart_candidate_reuse();
        test_unified_generic_support();
        test_unified_empty_support_growth();
        test_unified_empty_row_transition();
        test_post_x_dictionary_scaled_y_restart();
        test_post_x_wide_candidate_nnz();
        test_restart_delta_refresh_immediate_rebase();
        test_metric_widths_and_failures();
        test_trajectory();
        test_permanent_release_and_refix();
        test_empty_and_full_free_sets();
        test_five_percent_physical_entry();
        test_epoch_candidate_and_exit();
        std::cout << "sieving_epoch_gpu_test: PASS\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "sieving_epoch_gpu_test: FAIL: " << error.what() << '\n';
        return 1;
    }
}
