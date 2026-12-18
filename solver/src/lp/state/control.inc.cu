static void update_phase2_control(
    HPRLP_control_state *control,
    const HPRLP_progress_metrics &progress,
    const HPRLP_residuals &residuals,
    int iter,
    const HPRLP_parameters *param);

static void apply_periodic_control(
    HPRLP_control_state *control,
    const HPRLP_progress_metrics &progress,
    HPRLP_restart *restart,
    HPRLP_workspace_gpu *workspace,
    const HPRLP_residuals &residuals,
    int iter,
    const HPRLP_parameters *param,
    const std::string &status,
    bool use_best_sigma);

struct HPRLP_experiment_stage_timing {
    long long calls = 0;
    double seconds = 0.0;
};

struct HPRLP_experiment_phase_timing {
    HPRLP_experiment_stage_timing flush;
    HPRLP_experiment_stage_timing residual;
    HPRLP_experiment_stage_timing mask;
    HPRLP_experiment_stage_timing progress;
    HPRLP_experiment_stage_timing mode_maintenance;
    HPRLP_experiment_stage_timing full_check_update;
};

