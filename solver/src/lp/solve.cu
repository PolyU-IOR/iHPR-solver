// LP strategy, read from hprlp_solve_with_audit below. Keep all fragments
// in this translation unit. Setup guards and the face hook span multiple stages.
// Original-model attempts run inside the GPU presolver before ordinary reduction.
#include "state/solve_headers.cuh"

#include "state/control.inc.cu"
#include "dispatch/effective_parameters.inc.cu"
#include "../reporting/lp/policy.inc.cu"
#include "state/initialize.inc.cu"
#include "kernels/ranges.inc.cu"
#include "presolve/repair_bounds.inc.cu"
#include "scaling/selection.inc.cu"
#include "verification/checkpoint.cuh"
struct GpuPresolveRun {
    HPRLP_solution_summary summary;
    ihpr_scale::Screen screen;
    ihpr_face::Trial *trial = nullptr;
    bool price_retry = false;
};
static HPRLP_results HPRLP_main_solve_impl(
        const LP_info_cpu *lp_info_cpu,
        LP_info_gpu *preloaded_lp_info_gpu,
        const HPRLP_parameters *param,
        std::chrono::steady_clock::time_point first_device_ready,
        HPRLP_FLOAT presolve_time,
        HPRLP_FLOAT folding_time, LPCheckpoint& checkpoint, GpuPresolveRun* gpu_run=nullptr) {
    // Reject invalid parameters or ambiguous model ownership before scaling.
#include "state/session.inc.cu"
    const auto t_start_scaling = time_now();
    scaling(&lp_info_gpu, &scaling_info, &scaling_parameters,
            workspace.cublasHandle, use_extended_rms, preserve_rms_order);
    cudaDeviceSynchronize();
    phase_times.scaling_time = time_since(t_start_scaling);
    print_device_numerical_ranges(
        &lp_info_gpu, workspace.stream, "after scaling");
    // Successful setup transfers cleanup back to the existing iteration exit.
    setup_workspace_cleanup.release();
    setup_scaling_cleanup.release();
    setup_model_cleanup.release();

    // Without room for pattern probes, use the portable GPU backend.
#include "dispatch/selection.inc.cu"
    const auto t_start_power_iteration = time_now();
    if (general_motion)
        workspace.iteration_lambda = workspace.lambda_max = 1.;
    else
        compute_maximum_eigenvalue(&workspace);
#include "hpr/metric_guard.inc.cu"
#include "hpr/initialize.inc.cu"
    // The limit check inside the loop owns result collection and cleanup.
    ihpr_motion::Steps diagonal;
    const bool use_motion =
        general_motion || (hprlp_active_face() && param->check_iter == ihpr_policy::check_interval &&
                           workspace.A->rowPtr && workspace.AT->rowPtr);
    if (general_motion) diagonal.fixed = profile.primal_scale();
    ihpr_time::route(!use_motion ? "HPR" : general_motion ? "diagonal_HPR" : "penalty_face_HPR");
    if (use_motion)
        std::cout << "Iteration method: " << (general_motion ? "diagonal HPR" : "penalty face HPR") << '\n';
    epoch_start=time_now();
    checkpoint.settings = param;
    checkpoint.start = t_start_solve;
    checkpoint.repair = gpu_run && gpu_run->price_retry;
    checkpoint.trial = gpu_run ? gpu_run->trial : nullptr;
    // Observe and collect before advancing. A rejected face trial unwinds
    // through the audit entry below and still pays for its completed steps.
#include "hpr/loop.inc.cu"
}

#include "verification/audit.inc.cu"

// Solve an existing model. A null options pointer requests the native defaults.
static HPRLP_results solve_with_presolver(
        const LP_info_cpu *model, const HPRLP_parameters *param,
        bool finalize = true, double screen_time = 0.0, GpuPresolveRun* gpu_run=nullptr,
        bool outer_rows=false, HPRLP_lifted *reported=nullptr) {
    if (!model) {
        std::cerr << "[error] Null model pointer" << std::endl;
        return make_error_result("ERROR");
    }
#include "dispatch/offsets.inc.cu"
    LPCheckpoint checkpoint{model};
    checkpoint.terminal_only = outer_rows;
    auto publish = [&](HPRLP_results& result, HPRLP_solution_summary& summary,
                       const HPRLP_parameters& effective) {
        result.timing.presolve_time += screen_time;
        result.presolve_time += screen_time;
        result.timing.total_time += screen_time;
        if (!outer_rows) finish_original(model, summary, result, effective, finalize);
        if (gpu_run) gpu_run->summary = summary;
        if (reported) *reported = summary.lifted;
    };
    if (bypass_wide_presolve ||
        !actual_param->use_presolve ||
        actual_param->presolver == HPRLP_PRESOLVER_NONE) {
        const HPRLP_parameters effective =
            hprlp_effective_parameters(actual_param, model);
        hprlp_print_automatic_memory_policy(model, effective);
        HPRLP_compressible_memory_mode_guard compression_guard(
            hprlp_compression_mode(effective));
        HPRLP_results result = HPRLP_main_solve_impl(
            model, nullptr, &effective, {}, 0.0, 0.0, checkpoint, gpu_run);
        publish(result, checkpoint.summary, effective);
        return result;
    }

#include "state/reductions.inc.cu"
    if (use_gpu_presolver) {
#ifdef HPRLP_HAS_GPU_PRESOLVER
        HprlpGpuPresolveStatus presolve_status = HprlpGpuPresolveStatus::Failed;
        HprlpGpuPresolveTerminal presolve_terminal;
        presolve_ok = hprlp_run_with_certificate(
            model, actual_param, &reduced_device_model, &presolver_handle, &presolve_time, &folding_time,
            &first_device_ready, gpu_run != nullptr, nullptr, &presolve_status, &presolve_terminal,
            gpu_run ? ihpr_cert::try_original_model : nullptr);
        // A terminal flag on the reduced model supplies no witness.
        // Let the unified driver continue on the untouched original LP.
        if (gpu_run && ihpr_time::active && (presolve_status==HprlpGpuPresolveStatus::Unbounded ||
                                            presolve_status==HprlpGpuPresolveStatus::Infeasible)) {
            ihpr_time::route("unverified_presolve_fallback");
            presolve_status=HprlpGpuPresolveStatus::Failed;
            presolve_ok=false;
        }
        const auto record_terminal_time = [&](HPRLP_results& terminal) {
            terminal.timing.presolve_time = terminal.presolve_time = presolve_time + screen_time;
            terminal.folding_time = folding_time;
            terminal.timing.total_time = presolve_time + folding_time + screen_time;
        };
        if (presolve_status == HprlpGpuPresolveStatus::Optimal ||
            presolve_status == HprlpGpuPresolveStatus::Unbounded) {
            auto terminal = presolve_terminal.result;
            record_terminal_time(terminal);
            // Keep the solver's own retry state independent of the file
            // interface. This point was checked before downloading x,y,z.
            const auto& v=presolve_terminal.summary.lifted;
            if (gpu_run) gpu_run->summary.lifted = v;
            if (reported) *reported=v;
            if (auto c=ihpr_console::active; c && v.valid)
                c->lp=ihpr_console::lp_values(v);
            // A terminal callback can also return an independently verified ray.
            if (!std::strcmp(terminal.status,"OPTIMAL") && !v.passes(actual_param->stop_tol))
                std::strcpy(terminal.status,"POSTSOLVE_FAILED");
            if (!outer_rows) print_original_summary(terminal,presolve_terminal.summary);
            return terminal;
        }
        if (presolve_status == HprlpGpuPresolveStatus::Infeasible) {
            HPRLP_results terminal = make_error_result("INFEASIBLE");
            terminal.primal_obj = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
            terminal.residuals = terminal.gap = std::numeric_limits<HPRLP_FLOAT>::infinity();
            record_terminal_time(terminal);
            print_solution_summary(terminal, {});
            return terminal;
        }
        device_handoff_active = presolve_ok;
#else
        std::cerr << "[error] GPU-Preprocessor support was not compiled into this build"
                  << std::endl;
        return make_error_result("UNSUPPORTED_PRESOLVER");
#endif
    } else {
#include "presolve/pslp.inc.cu"
    }
    ihpr_difference::Reduction difference;
    if (gpu_run && device_handoff_active) {
        const auto phase = time_now();
        difference.reduce(reduced_device_model);
        presolve_time += time_since(phase);
    }
    const LP_info_cpu *solve_model =
        presolve_ok && !device_handoff_active ? &reduced_model : model;
#include "../reporting/lp/reduction.inc.cu"
#include "dispatch/handoff.inc.cu"
    checkpoint.device = device_handoff_active ? presolver_handle : nullptr;
    checkpoint.difference = &difference;
    checkpoint.terminal_only |= presolve_ok && !device_handoff_active;
    HPRLP_results result = HPRLP_main_solve_impl(
        device_handoff_active ? nullptr : solve_model,
        device_handoff_active ? &reduced_device_model : nullptr,
        &effective, first_device_ready, presolve_time,
        use_gpu_presolver ? folding_time : 0.0, checkpoint, gpu_run);
#include "postsolve/difference.inc.cu"
    // Record attempted presolve time even when presolve falls back to the
    // original model. This keeps the timing breakdown faithful to work done.
    result.timing.presolve_time = std::max(result.timing.presolve_time,presolve_time);
    result.presolve_time = result.timing.presolve_time;
    result.folding_time = use_gpu_presolver ? folding_time : 0.0;

    // Validate the recovered original point. Failed recovery discards its
    // vectors and sets POSTSOLVE_FAILED before the presolver is released.
#include "postsolve/recover.inc.cu"
    publish(result, final_summary, effective);
    return result;
}

#include "verification/guard.inc.cu"
#include "../api/lp/solve.inc.cu"
HPRLP_results hprlp_solve_with_audit(const LP_info_cpu *model, const HPRLP_parameters *param,
                                      ihpr_price::Report *audit,HPRLP_lifted *lifted) {
    if (audit) *audit={};
    if (lifted) *lifted={};
    namespace rows = hprlp::row_sparsify;
    HPRLP_parameters requested = param ? *param : HPRLP_parameters{};
    // Include startup, the inner summary and postsolve for every API caller.
    HPRLP_scoped_output_filter output_filter(requested.print_debug_info);
    const auto options = rows::environment_options(requested.device_number);
    if (!model || requested.max_iter < 0 || !(requested.stop_tol > 0) ||
        !std::isfinite(requested.stop_tol) || !(requested.time_limit > 0)) {
        return solve_with_presolver(model, param);
    }
    if (options.backend != rows::Backend::Cpu) {
        // GPU row sparsification runs inside the selected GPU presolver's Startup.
        // Final raw certification is independent of the row enable/hit state.
        if (!requested.use_presolve || requested.presolver != HPRLP_PRESOLVER_GPU)
            return solve_with_presolver(model, param, true, 0., nullptr, false, lifted);
        // The guard owns all trial buffers and restores the caller's hook
        // after every exit, including the price checks and limit returns.
        GpuPresolveRun run;
        ihpr_face::Trial trial(requested.stop_tol,run.screen);
        run.trial = &trial;
        run.price_retry = true;
        HprlpFaceHook hook{&trial, ihpr_face::Trial::prepare, ihpr_face::Trial::restore};
        auto saved_hook = hprlp_face_hook;
        auto guard = hprlp::make_scope_exit([&] {
            if (hook.x) hprlp_device_free(hook.x);
            if (hook.y) hprlp_device_free(hook.y);
            if (hook.z) hprlp_device_free(hook.z);
            hprlp_face_hook = saved_hook;
        });
        hprlp_face_hook = requested.check_iter == ihpr_policy::check_interval ? &hook : nullptr;
        auto trial_start = time_now();
        auto result = solve_with_presolver(model, param, false, 0.0, &run);
#include "state/charge.inc.cu"
        hprlp_face_hook = nullptr;
        if (!hook.active) result.timing.total_time += trial.extra;
        if (hook.active) {
            if (trial.accepted && run.summary.valid && !std::strcmp(result.status, "OPTIMAL")) {
                result.timing.total_time += trial.extra;
            } else {
                release_host_point(result);
                const double spent = time_since(trial_start);
                int used = std::max(0, result.iter);
                std::cout << "Iteration method: penalty face rejected, retrying with remaining budget\n";
                ihpr_time::route("penalty_face_rejected");
                if (spent >= requested.time_limit || used >= requested.max_iter) {
                    auto limit =
                        make_error_result(spent >= requested.time_limit ? "TIME_LIMIT" : "ITER_LIMIT");
                    limit.iter = used;
                    limit.timing.total_time = spent;
                    return limit;
                }
                requested.time_limit -= spent;
                requested.max_iter -= used;
                run = {};
                auto prior=result.timing;
                const double folding=result.folding_time;
                result = solve_with_presolver(model, &requested, false, 0., &run);
                include_prior(result,prior,folding);
                result.iter += used;
                result.timing.total_time += spent;
            }
        }
#include "verification/prices.inc.cu"
        ihpr_price::Report prices;
        bool price_ok=true;
        const bool checked_candidate = !std::strcmp(result.status,"OPTIMAL") ||
            (!std::strcmp(result.status,"POSTSOLVE_FAILED") && run.summary.valid && result.x);
        if (trial.priced && checked_candidate)
            price_ok=inspect(result,prices,NAN);
        // First try the original equations without elimination. A failed
        // lift with inflated reduced costs may then retry on the original
        // cost scale. Reuse the caller's remaining time and iteration caps.
        if (!hook.active && checked_candidate && run.summary.valid &&
            (!price_ok || (trial.priced && !run.summary.lifted.passes(tol)) ||
             run.summary.dual_residual > ihpr_policy::price_repair_threshold)) {
#include "corrections/price_retry.inc.cu"
        }
        // The lower bound can request a retry. The final FP64 test still
        // grades the actual price vector. File calls do this once, after
        // selecting the requested FP64 or expanded representation.
        if (!ihpr_time::active && prices.attempted && prices.valid &&
            (!std::strcmp(result.status,"OPTIMAL") || !std::strcmp(result.status,"POSTSOLVE_FAILED"))) {
            const auto begin=time_now();
            run.summary.lifted=ihpr::extended::verify(*model,result,{},tol).lifted();
            result.timing.total_time+=time_since(begin);
            price_ok=run.summary.lifted.passes(tol);
            std::strcpy(result.status,time_since(trial_start)>=requested.time_limit ? "TIME_LIMIT" :
                        price_ok ? "OPTIMAL" : "POSTSOLVE_FAILED");
        }
        if (audit) *audit=std::move(prices);
        if (lifted) *lifted=run.summary.lifted;
        // Preserve returned original-model metrics independently of the
        // already printed inner summary. Never rescan an invalid GPU result.
        if(run.summary.valid) finalize_result_metrics(model,run.summary,&result);
        if (!std::strcmp(result.status,"OPTIMAL") && (!price_ok || !run.summary.lifted.passes(tol)))
            std::strcpy(result.status,"POSTSOLVE_FAILED");
        return result;
    }
    ihpr_time::route("cpu_row_sparsify");
    auto stage = rows::presolve(model, options);
    rows::print_stage(stage, options.backend);
    // With no candidates, retain the original model without allocating
    // a CUDA context or an output matrix for row sparsification.
    if (!stage.changed()) {
        // Other reductions can still have changed the model. The presolver
        // has finalized its original metrics but its inner status is provisional.
        auto result=solve_with_presolver(model, param, true, stage.total_seconds,nullptr,false,lifted);
        ihpr_time::recovered();
        return result;
    }
    auto result = solve_with_presolver(stage.model(), &requested, false, 0., nullptr, true);
#include "postsolve/cpu_rows.inc.cu"
    return result;
}

#include "hpr/iteration/detail/solve_control.inc.cu"
