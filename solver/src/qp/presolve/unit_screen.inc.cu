            if(ihpr_certify::eligible(at.nrow,at.ncol,at.nnz+f.nq+f.nd)){
                using ihpr_certify::Bounds;
                // The raw linear side of each convex diagonal inequality
                // is a necessary bound. Require zero curvature on every
                // candidate direction for both Q and all quadratic rows.
                certificate=ihpr_certify::screen(at.nrow,at.ncol,a.c,
                    [&](size_t j){return Bounds{a.l[j],a.u[j]};},
                    [&](size_t i){return Bounds{a.AL[i],a.AU[i]};},
                    [&](auto emit){
                        for(size_t j=0;j<at.nrow;++j)
                            for(size_t k=at.row_ptr[j];k<at.row_ptr[j+1];++k)
                                emit(at.col_ind[k],j,at.values[k]);
                    },[&](auto &ray){
                        for(size_t k=0;k<f.nq;++k)if(f.Q[k].value!=0.)
                            ray[f.Q[k].row]=ray[f.Q[k].col]=0;
                        for(size_t k=0;k<f.nd;++k)if(f.D[k].value!=0.){
                            auto t=f.D[k];
                            require(t.col<at.nrow&&t.row<at.ncol&&std::isfinite(t.value)&&
                                    (t.value>0.?a.AL[t.row]==-INFINITY:a.AU[t.row]==INFINITY),
                                    "invalid quadratic side");
                            ray[t.col]=0;
                        }
                    });
            }
            if(ihpr_certify::found(certificate)){
                cuda_ok(cudaDeviceSynchronize());
                setup=elapsed(t)-load;
                return;
            }
