        // A rounded GPU dot product can hide lost bits in lifted prices.
        // Check the actual exported doubles independently, including z.
        const double tol=requested.stop_tol;
        auto inspect=[&](HPRLP_results &p,ihpr_price::Report &q,double known_lower) {
            const auto start=time_now();
            ihpr_time::route("host_price_audit");
            ihpr_time::Span verify(ihpr_time::Verify);
            q=ihpr_price::check(*model,p,tol);
            q.attempted=true;
            bool ok=q.valid;
            if (ok) {
                const auto s=hprlp::row_sparsify::validate_original(model,p).summary;
                double lb=std::fmax(q.lower_bound,known_lower);
                ok=s.lifted.passes(tol) && (!std::isfinite(lb) ||
                   s.primal_objective>=lb-tol*(1.+std::abs(lb-model->obj_constant)));
            }
            verify.end();
            p.timing.total_time+=time_since(start);
            ihpr_time::recovered();
            return ok;
        };
