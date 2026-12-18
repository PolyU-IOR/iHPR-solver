void hprlp_guard_optimum(HPRLP_results &r, int rows, double tolerance, bool valid) {
    if (!std::strcmp(r.status, "OPTIMAL") &&
        (!valid || !r.x || (rows && !r.y) || !r.z || !std::isfinite(r.primal_obj) ||
         !ihpr_policy::optimal_output(r.residuals,r.gap,tolerance)))
        std::strcpy(r.status, "POSTSOLVE_FAILED");
}

