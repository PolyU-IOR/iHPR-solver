    if (elapsed(start) > s.seconds || !std::strcmp(lp.status, "TIME_LIMIT"))
        code = HPRQP_STATUS_TIME_LIMIT;
    else if(candidate)
        code=lifted.passes(s.tol)
            ? HPRQP_STATUS_OPTIMAL : HPRQP_STATUS_POSTSOLVE_FAILED;
    else if(failed) code=HPRQP_STATUS_POSTSOLVE_FAILED;
    else if(ihpr_certify::found(certificate))
        code=certificate.multiplier?(certificate.direction?HPRQP_STATUS_PRIMAL_DUAL_INFEASIBLE:
            HPRQP_STATUS_PRIMAL_INFEASIBLE):HPRQP_STATUS_DUAL_INFEASIBLE;
    else if (!std::strcmp(lp.status, "MAX_ITER") || !std::strcmp(lp.status, "ITER_LIMIT"))
        code = HPRQP_STATUS_MAX_ITER;
