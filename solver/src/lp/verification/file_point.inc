    const bool base_optimal=!std::strcmp(lp.status,"OPTIMAL") ||
                            !std::strncmp(lp.status,"REDUCED_OPTIMAL_",16);
    const bool failed=!std::strcmp(lp.status,"POSTSOLVE_FAILED");
    const bool xp=format==PriceFormat::Extended;
    // A price audit identifies a recovered candidate. It cannot establish
    // convergence. Rebuild the sums from the actual requested format.
    const bool candidate=recovered() && !ihpr_certify::found(certificate) &&
        (base_optimal || (failed && prices.valid && (!xp || !price_terms().empty())));
    const bool recheck = candidate && (xp || prices.attempted || !lifted.valid);
    if (recheck) lifted={};
    if (recheck && elapsed(start)<s.seconds) {
        const auto check_start=Clock::now();
        if (xp || prices.attempted) {
            ihpr_time::route(xp?"verify_extended_lp":"verify_fp64_lp");
            ihpr_time::Span check(ihpr_time::Verify);
            verification=extended::verify(*model,lp,price_terms(),s.tol);
            lifted=verification.lifted();
            if (!xp) std::strcpy(lp.status,lifted.passes(s.tol) ? "OPTIMAL" : "POSTSOLVE_FAILED");
        } else {
            // An inner summary is insufficient when the original GPU
            // validation was unavailable. Never substitute a reduced point.
            ihpr_time::route("verify_raw_lp");
            try {
                lifted=hprlp::row_sparsify::validate_host_on_gpu(model.get(),lp,0).summary.lifted;
            } catch(const std::exception &) {
                lifted={};
            }
        }
        ihpr_time::recovered();
        verification_s=elapsed(check_start);
        lp.timing.total_time+=verification_s;
    }
