                    {
                        ihpr_time::Span span(ihpr_time::Recovery);
                        direction.resize(data.n);
                        cuda_ok(cudaMemcpy(direction.data(),audit.u,data.n*sizeof(double),cudaMemcpyDeviceToHost));
                        search.recover(direction);
                    }
