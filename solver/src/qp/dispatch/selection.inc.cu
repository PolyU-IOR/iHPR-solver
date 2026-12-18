    // Only an attempted prefix can exhaust the shared budget. D1 has
    // different precedence and is handled separately in adaptive().
    HPRQPStatus after_decline() const {
        if (remaining() <= 0.) return HPRQP_STATUS_TIME_LIMIT;
        if (!budget()) return HPRQP_STATUS_MAX_ITER;
        return HPRQP_STATUS_CONTINUE;
    }

    HPRQPStatus try_disjoint(size_t rows, size_t nnz) {
        const auto& p = gpu.problem->p;
        const bool eligible = p.qc.count && !p.Q.nnz && !p.qc.linear.nnz && p.qc.disjoint_quadratic_support &&
            p.A.nrow > p.qc.cone_dim && rows < (1u << 22) && nnz < 32*rows && !use_dense(p);
        if (!eligible) return HPRQP_STATUS_CONTINUE;

        try {
            if (run(true) == HPRQP_STATUS_OPTIMAL) return HPRQP_STATUS_OPTIMAL;
        } catch (const std::exception& e) {
            cuda_ok(cudaDeviceSynchronize());
            if (ihpr_console::verbose()) fprintf(stderr, "Equilibrated prefix unavailable: %s\n",e.what());
        }
        return after_decline();
    }

    HPRQPStatus try_cartesian() {
        const auto& p = gpu.problem->p;
        size_t n = p.Q.ncol, m = p.A.nrow;
        const bool eligible = !p.qc.count && 4 <= m && m <= 1024 && n <= 262144 &&
            4*n <= m*m && p.A.nnz == 2*n && p.Q.nnz > 4*n;
        if (!eligible) return HPRQP_STATUS_CONTINUE;

        auto started = Clock::now();
        double before = r.audit_s;
        bool solved = false;
        try {
            ihpr_time::route("cartesian");
            solved = cartesian(p, gpu.point, settings.tol, remaining() * .2, budget(), r.hpr,
                               r.restarts, [&]() { return check(gpu.point); });
        } catch (const std::exception& e) {
            cuda_ok(cudaDeviceSynchronize());
            if (ihpr_console::verbose()) fprintf(stderr, "Cartesian HPR declined: %s\n",e.what());
        }
        r.hpr_s += elapsed(started) - (r.audit_s - before);
        if (solved) {
            r.route = "HPR_cartesian";
            return HPRQP_STATUS_OPTIMAL;
        }
        return after_decline();
    }

    HPRQPStatus try_condensed() {
        const auto& p = gpu.problem->p;
        const bool eligible = (use_dense(p) && !affine_ball(p)) ||
            ((p.qc.count || p.Q.ncol > p.A.nrow || p.Q.nnz == p.Q.ncol) &&
             p.Q.ncol <= 8u*1024*1024 && p.A.nrow && p.A.nnz <= 10*p.A.nrow && p.Q.nnz <= p.Q.ncol);
        if (!eligible) return HPRQP_STATUS_CONTINUE;

        auto started = Clock::now();
        double before = r.audit_s;
        bool solved = false;
        auto initial = r.hpr.steps - r.hpr.corrections;
        r.route = "reduced_hpr";
        ihpr_time::route(r.route);
        try {
            solved = condensed(p, gpu.point, settings.tol, remaining(), budget(), r.hpr,
                               r.route, [&]() { return check(gpu.point); });
        } catch (const std::exception& e) {
            cuda_ok(cudaDeviceSynchronize());
            if (ihpr_console::verbose()) fprintf(stderr, "Condensation unavailable: %s\n",e.what());
        }
        r.hpr_s += elapsed(started) - (r.audit_s - before);
        auto steps = r.hpr.steps - r.hpr.corrections - initial;
        if (steps) r.restarts += (steps - 1) / 2;
        if (solved) {
            if (r.hpr.corrected) {
                if (!strcmp(r.route, "HPR_product")) r.route = "HPR_then_product_Newton";
                else if (!strcmp(r.route, "HPR_surface")) r.route = "HPR_then_trace_Newton";
                else r.route = "HPR_then_dense_normal";
            }
            return HPRQP_STATUS_OPTIMAL;
        }
        return after_decline();
    }
