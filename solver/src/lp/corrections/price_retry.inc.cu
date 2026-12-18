            const bool extra=trial.priced && run.screen.amplified;
            for (int pass=0; pass<1+int(extra); ++pass) {
                const bool reduced=pass!=0;
                double prior=time_since(trial_start);
                int used=result.iter;
                if (prior>=requested.time_limit || used>=requested.max_iter) break;
                auto options=requested;
                options.max_iter=std::min(requested.max_iter-used,200000);
                options.time_limit=std::min(6.,requested.time_limit-prior);
                GpuPresolveRun retry;
                ihpr_face::Trial repair(tol,retry.screen);
                retry.trial = &repair;
                retry.price_retry = !reduced && extra;
                HprlpFaceHook second{&repair,ihpr_face::Trial::prepare,ihpr_face::Trial::restore};
                auto clear=hprlp::make_scope_exit([&] {
                    hprlp_face_hook=nullptr;
                    if (second.x) hprlp_device_free(second.x);
                    if (second.y) hprlp_device_free(second.y);
                    if (second.z) hprlp_device_free(second.z);
                });
                if (reduced) {
                    retry.screen.extend=true;
                    hprlp_face_hook=&second;
                } else {
                    options.use_presolve=false;
                    options.presolver=HPRLP_PRESOLVER_NONE;
                    retry.screen=run.screen;
                    retry.screen.first=-1;
                }
                auto again=time_now();
                ihpr_time::route(reduced ? "original_scale_retry" : "original_retry");
                auto candidate=solve_with_presolver(model,&options,false,0.,&retry);
                hprlp_face_hook=nullptr;
                auto drop = hprlp::make_scope_exit([&] { release_host_point(candidate); });
                const auto &s=retry.summary;
                ihpr_price::Report next;
                bool checked=!second.active && (!std::strcmp(candidate.status,"OPTIMAL") ||
                    !std::strcmp(candidate.status,"POSTSOLVE_FAILED")) && s.valid &&
                    candidate.x && candidate.y && candidate.z &&
                    (!trial.priced || inspect(candidate,next,prices.lower_bound));
                bool ok=checked && s.lifted.passes(tol);
                // A diagnostic improvement is never a successful return.
                bool improved=reduced && repair.priced && next.valid &&
                    next.expanded_rd<prices.expanded_rd && next.expanded_rd<tol &&
                    std::abs(s.primal_objective-s.dual_objective) <
                        tol*(1.+std::abs(s.primal_objective-model->obj_constant));
                std::cout << "Recovery: " << (reduced ? "original scale " : "original equations ")
                          << (ok ? "accepted" : improved ? "candidate only" : "declined")
                          << " steps " << candidate.iter << "\n";
                if (ok || improved) {
                    std::swap(result,candidate);
                    run.summary=s;
                    prices=std::move(next);
                    price_ok=ok;
                }
                result.iter+=std::max(0,candidate.iter);
                result.timing.total_time=prior+time_since(again);
                include_prior(result,candidate.timing,candidate.folding_time);
                ihpr_time::recovered();
                if (ok) break;
            }
