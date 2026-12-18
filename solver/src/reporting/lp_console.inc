    const auto &r = s.lp;
    bool solved = s.code == HPRQP_STATUS_OPTIMAL;
    const auto &v=s.verification;
    const bool extended_point=xp && s.recovered() && !ihpr_certify::found(s.certificate);
    // The FP64 base and the returned point can have different outcomes.
    const char *native_status=s.fallback || solved || s.code==HPRQP_STATUS_POSTSOLVE_FAILED || s.code==HPRQP_STATUS_TIME_LIMIT
                              ? name(s.code) : r.status;
    const char *route = s.fallback ? "none" : "hpr_lp";
    if (api) {
        if(ihpr_console::active&&!s.fallback)ihpr_console::active->presolve=r.timing.presolve_time;
        api->clocks(s.recovered_ns, s.load_s, s.upload_s, context, 0., s.device_s, s.pre_upload_work);
        api->result.finish = route;
        if (auto* c = ihpr_console::active)
            api->result.work.restarts = c->reported_restarts();
        if (s.fallback) api->result.fallback = s.fallback;
    } else {
        if (xp && solved)
            std::printf("\nOPTIMAL (IHPRXP01). Original KKT %.9g, strict %.9g, %zu signed price terms.\n",
                        v.original(),v.strict(),s.price_terms().size());
        if (s.code==HPRQP_STATUS_POSTSOLVE_FAILED)
            std::puts("\nOriginal-model postsolve failed. Any saved point is a candidate only.");
        if (!xp && !solved && output && s.prices.valid && !s.prices.tail.empty()) {
            std::puts("CC_PRICE_TERMS_BEGIN diagnostic_only zero_based_column additive_hex");
            for (auto v : s.prices.tail) std::printf("%d %a\n",v.column,v.value);
            std::puts("CC_PRICE_TERMS_END");
        }
        const char *status = solved                              ? "solved"
                             : s.code==HPRQP_STATUS_POSTSOLVE_FAILED ? "postsolve_failed"
                             : ihpr_certify::found(s.certificate) ? "infeasible"
                             : s.code == HPRQP_STATUS_TIME_LIMIT ? "timeout"
                             : s.code == HPRQP_STATUS_MAX_ITER   ? "limit"
                             : s.fallback                        ? "unsupported"
                                                                 : "error";
        const char *backend = s.prices.attempted ? "cuda_host_price_audit" : "cuda_only";
        if (v.attempted) backend="cuda_host_price_verification";
        for (unsigned i=0; i<ihpr_time::work.used; ++i)
            if (!std::strcmp(ihpr_time::work.path[i],"cpu_row_sparsify"))
                backend="cuda_cpu_row_sparsify";
        std::printf("\nCC_NATIVE_RECEIPT {\"solver\":\"iHPR\",\"version\":\"" IHPR_VERSION "\",\"gpu_uuid\":\"%s\",\"requested\":\"%s\","
                    "\"native_status\":\"%s\",\"status\":\"%s\",\"selected\":\"%s\",\"finish\":\"%s\","
                    "\"route\":\"%s\",\"fallback\":\"%s\",\"backend\":\"%s\","
                    "\"clock\":\"HPRLP_time.total_time\",\"checked\":0,\"native_checked\":%d,"
                    "\"iter\":%d,\"lp_iter\":%d,\"n\":%zu,\"m\":%zu,\"qc\":0,\"sieved_iters\":%d",
                    gpu.c_str(), mode,
                    native_status, status, route,
                    route, route, s.fallback ? s.fallback : "none", backend,
                    int(solved), r.iter, r.iter, s.n, s.m,
                    r.sieved_active_iterations);
        if(!solved&&s.recovered())std::printf(",\"candidate_only\":true");
        if(s.lifted.valid){
            number("eta_p",s.lifted.eta_p);number("eta_d",s.lifted.eta_d);
            number("eta_gap",s.lifted.eta_gap);number("stop",s.stop());
        }
        if(!xp&&s.recovered()){
            std::printf(",\"base_status\":\"%s\",\"solution_format\":\"FP64\"",r.status);
            number("base_kkt",r.residuals);
            if(v.attempted)number("fp64_verify_s",s.verification_s);
        }
        if(extended_point) {
            std::printf(",\"solution_format\":\"IHPRXP01\",\"base_status\":\"%s\",\"price_terms\":%zu,"
                        "\"extended_attempted\":%s,\"extended_verified\":%s",r.status,s.price_terms().size(),
                        v.attempted?"true":"false",solved&&v.valid?"true":"false");
            number("base_kkt",r.residuals);
            number("extended_verify_s",s.verification_s);
            if (v.valid) {
                number("original_rp",v.rp); number("original_rd",v.rd); number("original_rg",v.rg);
                number("strict_rp",v.strict_p); number("strict_rd",v.strict_d); number("strict_rg",v.strict_gap);
                number("strict_stop",v.strict());
            }
        }
        if (s.prices.attempted)
            std::printf(",\"price_audit_valid\":%s",s.prices.valid ? "true" : "false");
        if (s.prices.valid) {
            number("fp64_stationarity",s.prices.fp64_rd);
            number("verified_dual_lower_bound",s.prices.lower_bound);
            number("diagnostic_expanded_stationarity",s.prices.expanded_rd);
            number("diagnostic_terms",s.prices.tail.size());
            if (v.valid && std::isfinite(s.prices.lower_bound))
                number("diagnostic_lower_bound_minus_primal",s.prices.lower_bound-v.p);
        }
        if(ihpr_certify::found(s.certificate)){
            printf(",");
            ihpr_certify::fields(stdout,s.certificate);
        }else if(v.valid){
            number("objective",v.p);
            number("dual_objective",v.d);
            number("kkt",v.original());
            number("gap",v.rg);
        }else{
            number("objective", r.primal_obj);
            number("kkt", r.residuals);
            number("gap", r.gap);
        }
        number("load_s", s.load_s);
        if(ihpr_console::active&&!s.fallback)ihpr_console::active->presolve=r.timing.presolve_time;
        ihpr_time::print(s.recovered_ns,s.load_s,s.upload_s,context,0.,s.device_s,s.pre_upload_work);
        number("call_s", s.call_s);
        number("save_s", save_s);
        number("reported_s", r.timing.total_time);
        number("presolve_s", r.timing.presolve_time);
        number("setup_s", r.timing.setup_time);
        number("scaling_s", r.timing.scaling_time);
        number("power_s", r.timing.power_iteration_time);
        number("iteration_s", r.timing.solve_time);
        number("analyze_s", r.timing.analyze_time);
        number("folding_s", r.folding_time);
        number("nnz", s.nnz);
        number("time4", r.time4);
        number("time6", r.time6);
        number("iter4", r.iter4);
        number("iter6", r.iter6);
        number("external_additions_s", s.dispatch_s);
    #define SAVE(x) number(#x, r.x)
        SAVE(interior_percentage);
        SAVE(sieved_activation_checks);
        SAVE(sieved_first_iteration);
        SAVE(sieved_rebuilds);
        SAVE(sieved_build_time);
        SAVE(sieved_last_trigger_iteration);
        SAVE(sieved_last_free_ratio);
        SAVE(sieved_last_trigger_residual);
        SAVE(sieved_last_trigger_sigma);
        SAVE(sieved_last_free_columns);
        SAVE(sieved_active_iteration_ratio);
        SAVE(sieved_average_column_ratio);
        SAVE(sieved_average_nnz_ratio);
        SAVE(sieved_minimum_column_ratio);
        SAVE(sieved_minimum_nnz_ratio);
        SAVE(sieved_lambda);
        SAVE(sieved_lambda_valid);
        SAVE(sieved_lambda_estimates);
        SAVE(sieved_lambda_iterations);
        SAVE(sieved_lambda_time);
        SAVE(iteration_lambda);
        SAVE(sieved_lambda_engaged);
        SAVE(sieved_lambda_activations);
        SAVE(sieved_lambda_retries);
    #undef SAVE
        puts("}");
    }
    if(auto c=ihpr_console::active){
        ihpr_console::Result out;
        out.status=native_status;
        out.route=route;out.witness=s.certificate;
        const auto &work=ihpr_time::work;
        out.hpr=work.task[ihpr_time::HPR].calls;
        out.interior=work.task[ihpr_time::Interior].calls;
        out.generation=work.task[ihpr_time::Exchange].calls;
        out.projection=work.task[ihpr_time::Projection].calls;
        if(!out.hpr&&solved){
            // Verification follows recovery. Preserve the actual presolver name.
            unsigned end=work.used;
            if(end&&ihpr_console::same(work.path[end-1],"verify_extended_lp"))--end;
            out.route=end&&c->reduced.m==0&&c->reduced.n==0&&work.rows==0
                      ? work.path[end-1] : "presolve";
            c->algorithm=out.route;
        }
        if(ihpr_certify::found(s.certificate))out.route="unit_certificate";
        out.linear=work.task[ihpr_time::Linear].calls;out.factors=work.task[ihpr_time::Factor].calls;
        out.native=false;
        out.examined=s.lifted.valid || v.attempted || s.code==HPRQP_STATUS_POSTSOLVE_FAILED;
        out.passed=solved;
        out.candidate=s.recovered();
        if(s.lifted.valid){
            out.v=ihpr_console::lp_values(s.lifted);
            out.kkt=s.stop();
            c->sample("Check",1,out.v,c->solve);
        }else if(!xp&&out.candidate){
            out.v.p=r.primal_obj;out.v.d=c->lp.d;
        }
        if(c->detailed()&&!s.fallback){
            if(s.verification_s>0.)c->timer(xp?"Extended check (incl.)":"LP check (incl.)",s.verification_s);
            c->timer("Call",s.call_s);c->timer("Save",save_s);c->timer("Reported",r.timing.total_time);
            c->timer("Setup",r.timing.setup_time);c->timer("LP scaling",r.timing.scaling_time);
            c->timer("Power",r.timing.power_iteration_time);c->timer("Iteration",r.timing.solve_time);
            c->timer("Analyze",r.timing.analyze_time);c->timer("Folding",r.folding_time);
            c->timer("Dispatch",s.dispatch_s);c->timer("Sieve build",r.sieved_build_time);
            c->timer("Sieve lambda",r.sieved_lambda_time);
            c->timer("Time at 1e-4",r.time4);c->timer("Time at 1e-6",r.time6);
        }
        if (api) api->finish(out, s.recovered() || ihpr_certify::found(s.certificate), xp);
        if(extended_point&&c->config.level)
            c->finish(out,ihpr_console::Text("  Point  IHPRXP01   Price terms  %zu   FP64 base  %s   Strict KKT  %s",
                      s.price_terms().size(),r.status,ihpr_console::number(v.valid?v.strict():ihpr_console::na).v).v);
        else if(solved && v.valid && v.original()>settings.tol && c->config.level)
            c->finish(out,ihpr_console::Text("  FP64   Lifted check passed   Two-norm KKT  %s   Base  %s",
                      ihpr_console::number(v.original()).v,r.status).v);
        else c->finish(out);
    }
