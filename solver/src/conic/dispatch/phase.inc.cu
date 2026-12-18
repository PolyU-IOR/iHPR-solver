            ihpr_time::route(name);
            Options part=opts;
            part.maxiter=std::min(ceiling,opts.maxiter-report.iter);
            Report sub;
            observed=false;
            auto t=Clock::now();
            ihpr_console::Offsets offsets(report.iter-report.corrections,report.corrections);
            try{run(part,sub);}
            catch(const std::exception& e){
                if(opts.verbose&&console.detailed())fprintf(stderr,"HPR fallback: %s\n",e.what());
                cuda_ok(cudaDeviceSynchronize());
                sub.solve=elapsed(t)-sub.analysis;
            }
            report.status=sub.status;report.route=sub.route;report.check=sub.check;
            observed=check.available && (observed||!strcmp(sub.route,"hpr_qr"));
            report.iter+=sub.iter;report.factors+=sub.factors;report.solves+=sub.solves;
            report.trials+=sub.trials;report.corrections+=sub.corrections;
            report.analysis+=sub.analysis;report.solve+=sub.solve;
