    auto recovery_start = std::chrono::steady_clock::now();
    ihpr_time::Span recovery(ihpr_time::Recovery);
    rows::Validation validation;
    try {
        if (result.x && result.y && result.z &&
            rows::postsolve(stage, &result, options.backend, options.device)) {
            ihpr_time::Span verify(ihpr_time::Verify);
            validation = rows::validate_original(model, result);
            if (validation.summary.lifted.passes(requested.stop_tol)) {
                ihpr_time::route("cpu_original_fp64");
                validation=rows::validate_host_on_gpu(model,result,options.device);
            }
        } else if (result.x || result.y || result.z ||
                   std::strcmp(result.status, "OPTIMAL") == 0) {
            release_host_point(result);
            std::strncpy(result.status, "POSTSOLVE_FAILED", sizeof(result.status)-1);
            result.status[sizeof(result.status)-1] = '\0';
        }
    } catch (const std::exception &error) {
        std::cerr << "[error] Row postsolve validation failed: " << error.what() << '\n';
        std::strncpy(result.status, "POSTSOLVE_FAILED", sizeof(result.status)-1);
        result.status[sizeof(result.status)-1] = '\0';
    }
    if (lifted) *lifted=validation.summary.lifted;
    if (!std::strcmp(result.status,"CANDIDATE") || !std::strcmp(result.status,"OPTIMAL")) {
        std::strcpy(result.status,validation.summary.lifted.passes(requested.stop_tol)
                                  ? "OPTIMAL" : "POSTSOLVE_FAILED");
        print_original_summary(result,validation.summary);
    }
    if (validation.summary.valid) finalize_result_metrics(model,validation.summary,&result);
    recovery.end();
    ihpr_time::recovered();
    const double recovery_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now()-recovery_start).count();
    result.timing.presolve_time += stage.total_seconds;
    result.presolve_time += stage.total_seconds;
    result.timing.total_time += stage.total_seconds + recovery_seconds;
    std::cout << "ROW_SPARSIFY_POSTSOLVE status=" << result.status
              << " original_kkt_pass=" << (!std::strcmp(result.status,"OPTIMAL"))
              << " cone=" << validation.cone_violation
              << " complementarity=" << validation.complementarity
              << " seconds=" << recovery_seconds << '\n';
