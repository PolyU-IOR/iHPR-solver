static void finalize_result_metrics(
        const LP_info_cpu *original_model,
        HPRLP_solution_summary summary,
        HPRLP_results *result) {
    if (!result) return;
    if (!summary.valid) {
        summary = evaluate_solution_summary(original_model, *result);
    }
    if (summary.valid) {
        const auto& v=summary.lifted;
        if (auto c = ihpr_console::active; c && v.valid)
            c->lp = ihpr_console::lp_values(v);
        result->primal_obj = summary.primal_objective;
        result->gap = summary.objective_gap;
        result->residuals = std::max(
            summary.primal_residual,
            std::max(summary.dual_residual, summary.objective_gap));
    }
}

static void finish_original(const LP_info_cpu *model, HPRLP_solution_summary& summary,
                            HPRLP_results& result, const HPRLP_parameters& options, bool finalize) {
    const bool pending = !std::strcmp(result.status,"CANDIDATE");
    const bool present = result.x && result.z && (result.y || !model->m);
    if (pending && present && !summary.valid) {
        // The iteration buffers had to be released before validation.
        const auto started=time_now();
        try {
            summary=hprlp::row_sparsify::validate_host_on_gpu(model,result,options.device_number).summary;
            ihpr_time::recovered();
        } catch (const std::exception& e) {
            std::cerr << "[warn] Original LP check failed: " << e.what() << '\n';
        }
        const double seconds=time_since(started);
        result.timing.total_time+=seconds;
        if (result.timing.solve_time+seconds >= options.time_limit)
            std::strcpy(result.status,"TIME_LIMIT");
    }
    if (!std::strcmp(result.status,"CANDIDATE") || !std::strcmp(result.status,"OPTIMAL")) {
        const bool ok = present && summary.lifted.passes(options.stop_tol);
        std::strcpy(result.status,ok ? "OPTIMAL" : "POSTSOLVE_FAILED");
    }
    if (pending) print_original_summary(result,summary);
    if (finalize) finalize_result_metrics(model,summary,&result);
}

HPRLP_results HPRLP_main_solve(const LP_info_cpu *lp_info_cpu,
                               const HPRLP_parameters *param) {
    const HPRLP_parameters effective =
        hprlp_effective_parameters(param, lp_info_cpu);
    HPRLP_scoped_output_filter output_filter(effective.print_debug_info);
    if (!effective.print_debug_info && lp_info_cpu && lp_info_cpu->A) {
        std::cout << "Original Model: nRow = " << lp_info_cpu->m
                  << ", nCol = " << lp_info_cpu->n
                  << ", nnz = " << lp_info_cpu->A->numElements << std::endl;
    }
    hprlp_print_automatic_memory_policy(lp_info_cpu, effective);
    HPRLP_compressible_memory_mode_guard compression_guard(
        hprlp_compression_mode(effective));
    LPCheckpoint checkpoint{lp_info_cpu};
    HPRLP_results result = HPRLP_main_solve_impl(
        lp_info_cpu, nullptr, &effective, {}, 0.0, 0.0, checkpoint);
    if (lp_info_cpu) finish_original(lp_info_cpu,checkpoint.summary,result,effective,true);
    return result;
}

