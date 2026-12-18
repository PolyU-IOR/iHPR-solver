        auto include_prior=[](HPRLP_results &current,const HPRLP_time &other,double folding) {
            current.folding_time+=folding;
            current.timing.presolve_time+=other.presolve_time;
            current.presolve_time=current.timing.presolve_time;
            current.timing.setup_time+=other.setup_time;
            current.timing.scaling_time+=other.scaling_time;
            current.timing.analyze_time+=other.analyze_time;
            current.timing.power_iteration_time+=other.power_iteration_time;
            current.timing.solve_time+=other.solve_time;
            current.time=current.timing.solve_time;
        };
