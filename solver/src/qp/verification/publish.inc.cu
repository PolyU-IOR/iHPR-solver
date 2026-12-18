    // A failed prefix can overwrite the last checked point. Never attach a
    // stale report to it or expose it via the device/certificate interface.
    if(r->audit_count && (code==HPRQP_STATUS_OPTIMAL||code==HPRQP_STATUS_MAX_ITER||
                         code==HPRQP_STATUS_TIME_LIMIT)){
        // Reporting only. Acceptance was already decided in the GPU kernel.
        Grade g=read_control(gpu->gate->out);
        r->lifted=g.lifted;r->direct=g.direct;r->checked=g.valid;
        if(auto c=ihpr_console::active)c->mps=ihpr_console::mps_values(g,gpu->problem->p.obj_constant);
        r->lifted.eta_qc=r->lifted.eta_comp=0.;
        r->change_inf=g.recovery;r->r_phi_inf=g.r_phi;r->r_k_inf=g.r_k;
        if(code==HPRQP_STATUS_OPTIMAL&&(!g.accepted||r->confirmations<=r->unconfirmed)){
            r->checked=0;code=HPRQP_STATUS_INVALID_ARGUMENT;
        }
        gpu->available=r->checked!=0;
    }
