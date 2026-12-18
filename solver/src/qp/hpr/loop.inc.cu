    HPRQPStatus run(bool support=false){
        ihpr_time::route("halpern");
        const auto &m=*gpu.problem;
        Point out=gpu.point;
        r.route=r.hpr.steps?"HPR_then_equilibrated":"general_hpr";
        auto t=Clock::now();
        Halpern h(m,r.hpr,true);
        ihpr_console::observe("HPR",r.hpr.steps-r.hpr.corrections);
        int epoch=std::min(budget(),64);
        bool valid=h.prefix(out,epoch);
        r.hpr_s+=elapsed(t);
        if(!valid)return HPRQP_STATUS_INVALID_ARGUMENT;
        if(check(out))return HPRQP_STATUS_OPTIMAL;
#ifdef CC_DIRECT
        if(support){
            if(budget()>0&&remaining()>0.&&sparse_trial(true))return HPRQP_STATUS_OPTIMAL;
            if(remaining()<=0.)return HPRQP_STATUS_TIME_LIMIT;
            return budget()?HPRQP_STATUS_CONTINUE:HPRQP_STATUS_MAX_ITER;
        }
#endif
        while(budget()>0 && remaining()>0){
            t=Clock::now();
            h.restart(out,gpu.gate->out,settings.adaptive!=0);
            if(auto c=ihpr_console::active)c->restart(r.hpr.steps-r.hpr.corrections,"Halpern");
            ++r.restarts;
            epoch=std::min({budget(),epoch+(epoch+1)/2,8192});
            valid=h.prefix(out,epoch);
            r.hpr_s+=elapsed(t);
            if(!valid)return HPRQP_STATUS_INVALID_ARGUMENT;
            if(check(out))return HPRQP_STATUS_OPTIMAL;
        }
        return budget()?HPRQP_STATUS_TIME_LIMIT:HPRQP_STATUS_MAX_ITER;
    }
