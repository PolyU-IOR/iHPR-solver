#ifdef CC_DIRECT
    HPRQPStatus metric(int steps,double seconds,bool automatic=false){
        ihpr_time::route("metric");
        auto t=Clock::now();
        double before=r.audit_s;
        bool prefix=r.hpr.steps>0;
        r.route=prefix?"D1_then_hpr_metric":"hpr_metric";
        CCDeviceStats extra{};
        ihpr_console::Offsets offsets(r.hpr.steps-r.hpr.corrections,r.hpr.corrections);
        HPRQPStatus code=HPRQP_STATUS_CONTINUE;
        try{
            code=gd::quadratic_metric(gpu.problem->p,gpu.point,gpu.gate->out,settings.tol,seconds,
                                     steps,extra,automatic,[&](){return check(gpu.point,true);});
        }catch(const std::exception& e){
            if(!automatic)throw;
            // Keep the first-order path available for unsupported fill,
            // allocation failure or a failed sparse factorization.
            cuda_ok(cudaDeviceSynchronize());
            if(ihpr_console::verbose())fprintf(stderr,"HPR metric phase unavailable: %s\n",e.what());
        }
        r.hpr_s+=elapsed(t)-(r.audit_s-before);
        r.hpr.steps+=extra.steps;
        r.hpr.corrections+=extra.corrections;
        if(auto c=ihpr_console::active)c->corrections=r.hpr.corrections;
        r.hpr.trials+=extra.trials;
        if(extra.corrected){
            r.hpr.corrected=1;
            r.route=extra.corrected==3?"HPR_then_pivoted_Newton":
                    extra.corrected==2?"HPR_then_proximal_Newton":"HPR_then_cone_Newton";
        }
        r.hpr.factors+=extra.factors;
        r.hpr.solves+=extra.solves;
        r.hpr.device_bytes=std::max(r.hpr.device_bytes,extra.device_bytes);
        auto epochs=(extra.steps-extra.corrections+1)/2;
        if(epochs)r.restarts+=epochs-!prefix;
        return code;
    }
#endif
