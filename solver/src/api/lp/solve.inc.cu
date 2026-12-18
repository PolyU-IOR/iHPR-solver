HPRLP_results solve(const LP_info_cpu *model, const HPRLP_parameters *param) {
    return hprlp_solve_with_audit(model,param,nullptr);
}

