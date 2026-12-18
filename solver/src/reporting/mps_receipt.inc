const char *name(HPRQPStatus code){
    switch(code){
    case HPRQP_STATUS_OPTIMAL:return "OPTIMAL";
    case HPRQP_STATUS_PRIMAL_INFEASIBLE:return "PRIMAL_INFEASIBLE";
    case HPRQP_STATUS_DUAL_INFEASIBLE:return "DUAL_INFEASIBLE";
    case HPRQP_STATUS_PRIMAL_DUAL_INFEASIBLE:return "PRIMAL_DUAL_INFEASIBLE";
    case HPRQP_STATUS_POSTSOLVE_FAILED:return "POSTSOLVE_FAILED";
    case HPRQP_STATUS_MAX_ITER:return "MAX_ITER";
    case HPRQP_STATUS_TIME_LIMIT:return "TIME_LIMIT";
    case HPRQP_STATUS_NOT_IMPLEMENTED:return "NOT_IMPLEMENTED";
    case HPRQP_STATUS_ALLOCATION_FAILED:return "ALLOCATION_FAILED";
    default:return "INVALID_ARGUMENT";
    }
}
void number(const char *key,double v){
    printf(",\"%s\":",key);
    if(std::isfinite(v))printf("%.17g",v);else printf("null");
}
void receipt(const std::string &gpu,const CCGPUReport &r,
             ihpr::detail::FileCall* api, const char *requested=nullptr,
             const char *fallback=nullptr, double dispatch=0.){
    const char *status=r.code==HPRQP_STATUS_OPTIMAL?"solved":ihpr_certify::found(r.certificate)?"infeasible":
        r.code==HPRQP_STATUS_TIME_LIMIT?"timeout":r.code==HPRQP_STATUS_MAX_ITER?"limit":"error";
    const auto &h=r.hpr;
    if (api) {
        // A failed open or exhausted budget can leave the entire report empty.
        if (r.n || r.m || r.recovered_ns || r.input_bytes)
            api->clocks(r.recovered_ns, r.read_s, r.upload_s, r.context_s, r.read_overlap_s,
                        r.device_s, dispatch);
        else if (requested) {
            api->result.timing.pre_upload_work = dispatch;
            api->result.timing.context = r.context_s;
        }
        if (fallback) api->result.fallback = fallback;
        auto& w = api->result.work;
        w.restarts = r.restarts;
        w.audits = r.audit_count;
        w.confirmations = r.confirmations;
        w.unconfirmed = r.unconfirmed;
    } else {
        printf(IHPR_RECEIPT "\"gpu_uuid\":\"%s\",\"status\":\"%s\",\"native_status\":\"%s\","
               "\"route\":\"%s\",\"backend\":\"cuda_only\",\"reader\":\"mps_cards\","
               "\"n\":%zu,\"m\":%zu,\"qc\":%zu,\"iter\":%zu,\"checked\":%d,\"audits\":%zu,"
               "\"restarts\":%zu,"
               "\"factors\":%zu,\"solves\":%zu,"
               "\"a_calls\":%zu,\"at_calls\":%zu,\"q_calls\":%zu,\"projections\":%zu,"
               "\"hpr_launches\":%zu,\"hpr_device_bytes\":%zu,"
               "\"model_bytes\":%zu,\"monitor_bytes\":%zu,\"output_bytes\":%zu,\"h2d_bytes\":%zu",
               gpu.c_str(),status,name(r.code),r.route?r.route:"none",
               r.n,r.m,r.qc,h.steps,r.checked,r.audit_count,r.restarts,
               h.factors,h.solves,h.a_calls,h.at_calls,h.q_calls,h.projections,
               h.kernel_launches,h.device_bytes,r.model_bytes,r.monitor_bytes,r.output_bytes,r.input_bytes);
        printf(",\"correction_trials\":%zu,\"corrections\":%zu,\"hpr_steps\":%zu",h.trials,h.corrections,h.steps-h.corrections);
        if(requested){
            printf(",\"requested\":\"%s\",\"fallback\":\"%s\",\"finish\":\"%s\"",
                   requested,fallback,r.route?r.route:"none");
            number("external_additions_s",dispatch);
        }
        number("load_s",r.load_s);number("setup_s",r.setup_s);number("call_s",r.call_s);
        ihpr_time::print(r.recovered_ns,r.read_s,r.upload_s,r.context_s,r.read_overlap_s,r.device_s,dispatch);
        number("iteration_s",r.solve_s);number("hpr_s",r.hpr_s);
        if(ihpr_certify::found(r.certificate)){printf(",");ihpr_certify::fields(stdout,r.certificate);}
        number("verify_s",r.audit_s);number("recovery_inf",r.change_inf);
        printf(",\"confirmations\":%zu,\"unconfirmed\":%zu",r.confirmations,r.unconfirmed);
        number("confirmation_s",r.confirmation_s); // included in verify_s
        if(r.has_w){
            number("qw_qx_inf",r.qw_qx_inf);
            number("dual_equality_inf",r.dual_equality_inf);
        }
        if(r.oracles.timed){
            const char *names[]={"q","a","at","prox","project","update"};
            printf(",\"oracles\":{");
            for(int i=0;i<CC_OP_COUNT;i++)printf("%s\"%s\":{\"count\":%zu,\"seconds\":%.17g}",
                i?",":"",names[i],r.oracles.calls[i],r.oracles.seconds[i]);
            printf("}");
        }
        if(r.checked){
            number("stop",r.lifted.stop);number("eta_gap",r.lifted.eta_gap);number("eta_p",r.lifted.eta_p);number("eta_d",r.lifted.eta_d);
            number("primal",r.lifted.primal);number("dual",r.lifted.dual);number("objective",r.lifted.objective);
            number("direct_gap",r.direct.eta_gap);number("direct_p",r.direct.eta_p);
            number("direct_d",r.direct.eta_d);number("direct_qc",r.direct.eta_qc);
            number("direct_comp",r.direct.eta_comp);number("direct_stop",r.direct.stop);
            number("r_phi_inf",r.r_phi_inf);number("r_k_inf",r.r_k_inf);
        }
        puts("}");fflush(stdout);
    }
    if(auto c=ihpr_console::active){
        using namespace ihpr_console;
        Result out;
        out.status=name(r.code);out.route=r.route;out.witness=r.certificate;
        out.hpr=h.steps-h.corrections;out.newton=h.corrections;out.trials=h.trials;
        out.factors=h.factors;out.linear=h.solves;
        out.examined=r.checked||r.unconfirmed;
        out.passed=r.checked&&r.confirmations>r.unconfirmed;
        out.candidate=r.checked;
        if(r.checked){
            out.v=c->mps;
            c->terminal(out.v,out.hpr,out.newton);
        }
        if(c->detailed()){
            c->restarts=r.restarts;
            c->timer("Load",r.load_s);c->timer("Setup",r.setup_s);c->timer("Call",r.call_s);
            c->timer("Iteration",r.solve_s);c->timer("HPR",r.hpr_s);
            c->timer("Verify",r.audit_s);c->timer("Confirmation",r.confirmation_s);
            if(requested)c->timer("Dispatch",dispatch);
            if(r.checked)c->note(Text("    Offset-inclusive objective %s   Direct QC %s   Complementarity %s",
                ihpr_console::number(r.lifted.objective,"%+.12e").v,ihpr_console::number(r.direct.eta_qc).v,
                ihpr_console::number(r.direct.eta_comp).v));
            if(r.oracles.timed){
                const char *op[]={"Q","A","AT","Prox","Project","Update"};
                for(int i=0;i<CC_OP_COUNT;++i)c->timer(op[i],r.oracles.seconds[i]);
            }
        }
        if (api) api->finish(out, r.checked || ihpr_certify::found(r.certificate));
        c->finish(out);
    }
}
