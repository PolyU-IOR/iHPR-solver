    auto r=report.check;
    double call;
    if (api) {
        api->result.work.restarts = console.reported_restarts();
        api->clocks(ihpr_time::ns(timing.point), reading.seconds(), timing.upload_seconds(),
                    context.seconds(), reading.overlap(context), timing.solve_seconds(), preparing.seconds());
        call = elapsed(start);
    } else {
        printf(IHPR_RECEIPT "\"native_status\":\"%s\",\"route\":\"%s\",\"n\":%d,\"m\":%d,"
               "\"nnz\":%zu,\"iter\":%d,\"factors\":%d,\"solves\":%d",
               report.status,report.route,data.n,data.m,data.edges.size(),report.iter,report.factors,report.solves);
        printf(",\"hpr_steps\":%d,\"corrections\":%d,\"correction_trials\":%d",
               report.iter-report.corrections,report.corrections,report.trials);
        number("load_s",read);number("setup_s",report.setup);number("analysis_s",report.analysis);
        number("prepare_s",std::chrono::duration<double>(timing.begin-start).count()-read);
        ihpr_time::print(ihpr_time::ns(timing.point),reading.seconds(),timing.upload_seconds(),
                         context.seconds(),reading.overlap(context),timing.solve_seconds(),preparing.seconds());
        number("iteration_s",report.solve);call=elapsed(start);number("call_s",call);
    }
    ihpr_console::Result out;
    out.status=report.status;out.route=report.route;out.hpr=report.iter-report.corrections;
    out.newton=report.corrections;out.trials=report.trials;out.factors=report.factors;out.linear=report.solves;
    console.timer("Load",read);console.timer("Setup",report.setup);console.timer("Analysis",report.analysis);
    console.timer("Prepare",std::chrono::duration<double>(timing.begin-start).count()-read);
    console.timer("Iteration",report.solve);console.timer("Call",call);
    if(certified){
        if (!api) printf(",");
        out.witness=unit;
        if (ihpr_certify::found(unit)) {
            if (!api) ihpr_certify::fields(stdout, unit);
        } else {
            if (!api) ray::print(proof);
            double norm=0.;
            for(auto x:direction)norm=std::max(norm,std::abs(x));
            if (!api) { number("norm_inf", norm); number("tolerance", opts.tol); }
            out.ray=true;out.residual=proof.residual;out.cost=proof.cost;out.upper=proof.upper;
            out.margin=proof.margin;out.norm=norm;
        }
        if (!api) puts("}");
    } else {
        if (!api) {
            number("objective",r.pobj);number("dual",r.dobj);number("residual",r.score);
            number("eta_gap",r.rg);number("eta_p",r.rp);number("eta_d",r.rd);
            number("stop",r.score);
            number("cone",r.rk);number("comp",r.rc);
            puts("}");
        }
        out.examined=observed;out.candidate=observed&&!r.bad;
        out.passed=observed&&!r.bad&&!r.blocked&&std::isfinite(r.score)&&r.score<=opts.tol;
        if(observed)out.v=ihpr_console::values(r);
    }
    if (api) api->finish(out, saved);
    console.finish(out);
    return 0;
