#pragma once

// Only for owned host vectors. Keep the status, charges and diagnostics.
static inline void release_host_point(HPRLP_results& point) noexcept {
    std::free(point.x);
    std::free(point.y);
    std::free(point.z);
    point.x = point.y = point.z = nullptr;
}

inline void print_original_summary(const HPRLP_results& result, HPRLP_solution_summary summary) {
    const auto& v = summary.lifted;
    if (v.valid) {
        summary.primal_residual = v.eta_p;
        summary.dual_residual = v.eta_d;
        summary.objective_gap = v.eta_gap;
        summary.primal_objective = v.primal;
        summary.dual_objective = v.dual;
    }
    print_solution_summary(result, summary);
}

// A working pair may request verification. Only the original coordinates
// can pass it. Keep iteration storage intact until that decision is made.
struct LPCheckpoint {
    explicit LPCheckpoint(const LP_info_cpu *lp) : model(lp) {}
    LPCheckpoint(const LPCheckpoint&) = delete;
    LPCheckpoint& operator=(const LPCheckpoint&) = delete;
    const LP_info_cpu *model;
    LP_info_gpu original{};
    void *device = nullptr;
    const ihpr_difference::Reduction *difference = nullptr;
    bool terminal_only = false;
    HPRLP_solution_summary summary{};
    HPRLP_results point{};
    // Stays true after transfer. The output already uses original coordinates
    // and must skip both difference expansion and presolver replay.
    bool original_ready = false;
    const HPRLP_parameters *settings = nullptr;
    ihpr_time::Clock::time_point start{};
    bool at_limit = false, repair = false;
    const ihpr_face::Trial *trial = nullptr;

    void discard() {
        release_host_point(point);
        original_ready = false;
        summary = {};
    }
    ~LPCheckpoint() {
        discard();
        if (original.A) free_lp_info_on_error(&original);
    }

    void transfer(HPRLP_results& output) {
        output.x = point.x;
        output.y = point.y;
        output.z = point.z;
        point.x = point.y = point.z = nullptr;
    }

    bool fallback(const HPRLP_solution_summary& s) const {
        return hprlp_active_face() || (trial && trial->priced) ||
               (repair && s.dual_residual > ihpr_policy::price_repair_threshold);
    }

    static bool keep(void *context, const HPRLP_solution_summary& s) {
        auto& self = *static_cast<LPCheckpoint*>(context);
        return self.at_limit || s.lifted.passes(self.settings->stop_tol) ||
               self.fallback(s) || time_since(self.start) >= self.settings->time_limit;
    }

    static bool inspect(void *context, double *x, double *y, double *z) {
        auto& self = *static_cast<LPCheckpoint*>(context);
        namespace rows = hprlp::row_sparsify;
#ifdef HPRLP_HAS_GPU_PRESOLVER
        if (self.device) {
            ihpr_device::Buffer<double> expanded;
            if (self.difference && self.difference->before) {
                self.difference->expand(y, expanded);
                y = expanded.p;
            }
            rows::Validation check;
            if (hprlp_check_pair({x,y,z,context,keep},self.device,self.model,&self.point,&check))
                self.summary = check.summary;
            return false; // the device presolver owns the only download
        }
#endif
        if (!self.original.A) rows::upload_raw_device(self.model, &self.original);
        self.summary = rows::validate_device(&self.original,x,y,z).summary;
        return keep(context,self.summary);
    }

    bool evaluate(HPRLP_workspace_gpu& workspace, Scaling_info& scaling, bool final_step) {
        at_limit = final_step;
        if (terminal_only) return false;
        try {
            HPRLP_results plain{};
            collect_solution_with_device_hook(&workspace,&scaling,&plain,inspect,this);
            if (!device) point = plain;
            original_ready = point.x && point.z && (point.y || !model->m);
            return summary.valid;
        } catch (const std::exception& e) {
            // Terminal collection can release iteration buffers first.
            std::cerr << "[warn] Rechecking after iteration cleanup: " << e.what() << '\n';
            discard();
            if (original.A) {
                free_lp_info_on_error(&original);
                original = {};
            }
            return false;
        }
    }
};
