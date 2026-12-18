            // Use the same solver on normalized homogeneous equations.
            pool.clear();
            try{
                Pool aux;
                auto &b=search.model;
                bool wide=b.edges.size()>=size_t(b.size())*8;
                Graph layout(b,nullptr,wide);
                Model q=upload(b,layout,aux);
                Audit audit(q,aux,2*b.edges.size(),opts.tol);
                auto examine=[&](State s){
                    ihpr_time::Span span(ihpr_time::Verify);
                    return audit.eval(s);
                };
                {
                    ihpr_time::Span scale(ihpr_time::Scaling);
                    equilibrate(q,aux);
                    cuda_ok(cudaDeviceSynchronize());
                }
                Options o=opts;
                o.maxiter=std::min(opts.maxiter/2,256);
                o.seconds=std::min(opts.seconds*.5,elapsed(start)+20.);
                if(wide){
                    auto f=std::async(std::launch::deferred,[&]{return Border(b);});
                    hpr::scaled<Dense>(b,std::ref(f),q,o,report,start,examine,{},true,true);
                }else{
                    auto f=std::async(std::launch::deferred,[&]{return Pattern(b,layout);});
                    hpr::scaled<Linear>(b,std::ref(f),q,o,report,start,examine,{},true);
                }
                if(audit.available&&!strcmp(report.status,"OPTIMAL")){
#include "../postsolve/direction.inc.cu"
                    ihpr_time::Span span(ihpr_time::Verify);
                    certified=ray::certify(data,direction,opts.tol,proof);
                }
                cuda_ok(cudaDeviceSynchronize());
                if(certified)timing.recovered();
            }catch(const std::exception &e){
                if(opts.verbose&&console.detailed())fprintf(stderr,"Direction declined: %s\n",e.what());
                cuda_ok(cudaDeviceSynchronize());
            }
            console.suspended=false;
            if(console.detailed())console.note(ihpr_console::Text("  Direction search   %d steps   %s",
                report.iter,certified?"verified":"declined"));
            search.release();
