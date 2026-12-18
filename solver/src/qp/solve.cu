// Start at Run::select. Only the adaptive route tries the bounded prefixes.
// Run borrows the open session. Every optional method spends this same
// budget. D1 can continue from its shadow. A sparse trial must pass check().
// Screening and route decisions still include host work.
#include "../../include/ihpr/qp.h"
#include "../reporting/timing.hpp"
#include "../common/certificate.hpp"
#include "hpr/halpern.cuh"
#include "verification/accurate/guard.cuh"
#include "hpr/maps.cuh"
#ifdef CC_DIRECT
#include "conic_bridge/qp.cuh"
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <omp.h>
#include <vector>
#include "state/session.inc.cu"
namespace {
#include "dispatch/forecast.inc.cu"
struct Run {
    CCGPU &gpu;
    const CCGPUSettings &settings;
    CCGPUReport &r;
    Clock::time_point start=Clock::now();
    double remaining() const { return settings.seconds - elapsed(start); }
    int budget() const { return settings.max_iterations - int(r.hpr.steps); }
#include "verification/audit.inc.cu"
#include "corrections/sparse_trial.inc.cu"
#include "hpr/formulation.inc.cu"
#include "conic_bridge/metric.inc.cu"
#include "dispatch/method.inc.cu"
#ifdef CC_DIRECT
#include "dispatch/selection.inc.cu"
#include "dispatch/d1_limits.inc.cu"
#endif

    struct Selection {
        HPRQPStatus code;
        bool finish = true;
    };

    Selection select(CCMethod method, double sigma, int profile) {
        if (ihpr_certify::found(gpu.certificate)) return {unit_certificate()};
        if (method == CC_MAP_HPR) return {adaptive()};
        if (method == CC_MAP_METRIC) {
#ifdef CC_DIRECT
            return {metric(budget(), remaining())};
#else
            // No phase started. Skip synchronization and point publication.
            return {HPRQP_STATUS_NOT_IMPLEMENTED, false};
#endif
        }
        if (method == CC_MAP_AUTO) return {run()};
        return {formulation(method, sigma, profile != 0)};
    }

    HPRQPStatus adaptive() {
        HPRQPStatus code = HPRQP_STATUS_CONTINUE;
#ifdef CC_DIRECT
        const auto& p = gpu.problem->p;
        const size_t rows = p.Q.ncol + p.A.nrow, nnz = p.Q.nnz + p.A.nnz;

        // A decline or a nonterminal attempt leaves the remaining budget live.
        code = try_disjoint(rows, nnz);
        if (code != HPRQP_STATUS_CONTINUE) return code;
        code = try_cartesian();
        if (code != HPRQP_STATUS_CONTINUE) return code;
        code = try_condensed();
        if (code != HPRQP_STATUS_CONTINUE) return code;

        const auto [bounded, sparse, examine] = d1_limits(rows, nnz);
#else
        constexpr int examine = 32768;
#endif
        try {
            code = formulation(CC_MAP_D1_SCALED, 1., false, examine);
        } catch (const std::invalid_argument& e) {
            cuda_ok(cudaDeviceSynchronize());
            if(ihpr_console::verbose())fprintf(stderr,"D1 unavailable: %s\n",e.what());
        } catch (const std::bad_alloc&) {
            // D1's private graph buffers have been released.
            cuda_ok(cudaDeviceSynchronize());
            if(ihpr_console::verbose())fprintf(stderr,"D1 allocation failed, trying matrix-free HPR\n");
            if (remaining() <= 0) return HPRQP_STATUS_TIME_LIMIT;
            if (!budget()) return HPRQP_STATUS_MAX_ITER;
            return run();
        }
        // A terminal D1 result wins. A decline at the step cap retains the
        // public INVALID_ARGUMENT exit, unlike the allocation-failure path.
        if (code != HPRQP_STATUS_CONTINUE && code != HPRQP_STATUS_INVALID_ARGUMENT) return code;
        if (!budget()) return HPRQP_STATUS_INVALID_ARGUMENT;
        if (remaining() <= 0) return HPRQP_STATUS_TIME_LIMIT;
#ifdef CC_DIRECT
        if (bounded || sparse) {
            code = metric(std::min(bounded ? 2048 : 512, budget()),
                          remaining() * (bounded ? .75 : .25), true);
            if (code == HPRQP_STATUS_OPTIMAL) return code;
            if (remaining() <= 0) return HPRQP_STATUS_TIME_LIMIT;
            if (!budget()) return HPRQP_STATUS_MAX_ITER;
        }
#endif
        ++r.restarts;
        return run();
    }
#include "hpr/loop.inc.cu"
};
}
#include "../api/qp.inc.cu"
