    bool check(Point trial,bool metric=false){
        ihpr_time::Span verification(ihpr_time::Verify);
        auto t=Clock::now();
        auto c=ihpr_console::active;
        const bool display=c&&c->config.level>=2&&!metric&&!c->suspended;
        Grade grade;
        bool ok=gpu.gate->evaluate(trial,settings.tol,display?&grade:nullptr);
        if(ok){
            // A compensated monitor can still lose tiny terms in severely
            // cancelling sums. Enclose all three residuals on the same GPU
            // point before allowing an optimal return.
            auto confirm_start=Clock::now();
            ok=accurate::confirm(gpu.problem->p,trial,settings.tol);
            ++r.confirmations;
            if(!ok)++r.unconfirmed;
            r.confirmation_s+=elapsed(confirm_start);
        }
        r.audit_s+=elapsed(t);++r.audit_count;
        if(display){
            const auto &h=r.hpr;
            bool correction=h.corrections>c->corrections;
            c->corrections=h.corrections;
            auto row=ihpr_console::mps_values(grade,gpu.problem->p.obj_constant);
            c->sample(correction?"Newton":"HPR",correction?h.corrections:h.steps-h.corrections,row);
        }
        return ok;
    }
