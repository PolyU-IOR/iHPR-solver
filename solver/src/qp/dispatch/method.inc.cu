    HPRQPStatus unit_certificate() {
        gpu.certificate.tolerance = settings.tol;
        auto& w = r.certificate = gpu.certificate;
        r.route = "unit_certificate";
        if (!w.multiplier) return HPRQP_STATUS_DUAL_INFEASIBLE;
        return w.direction ? HPRQP_STATUS_PRIMAL_DUAL_INFEASIBLE
                           : HPRQP_STATUS_PRIMAL_INFEASIBLE;
    }
