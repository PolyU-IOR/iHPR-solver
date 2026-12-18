namespace {
using namespace gd;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
struct File {
    CCFile f{};
    ~File(){cc_file_release(&f);}
};
}
struct CCGPU {
    std::unique_ptr<Problem> problem;
    Pool memory;
    Point point{};
    std::unique_ptr<Monitor> gate;
    double load=0,setup=0;
    ihpr_time::Interval reading,context;
    bool available=false;
    IHPRCertificate certificate{};
    explicit CCGPU(const char *file){
        {
            File reader;
            auto t=Clock::now();
            // Read only the current file while the calling thread initializes
            // its CUDA context. Reserve one of the allotted threads for CUDA.
            int nt=std::min(8,omp_get_max_threads());
#ifdef CC_SERIAL_OPEN
            nt=1;
#endif
            if(nt>1){
                auto input=std::async(std::launch::async,[&](){
                    omp_set_num_threads(nt-1);
                    reading.begin=Clock::now();
                    int rc=cc_file_read(file,&reader.f);
                    reading.end=Clock::now();
                    load=elapsed(t);
                    return rc;
                });
                context.begin=Clock::now();
                cuda_ok(cudaFree(nullptr));
                context.end=Clock::now();
                require(!input.get(),"unsupported MPS syntax");
            }else{
                reading.begin=Clock::now();
                require(!cc_file_read(file,&reader.f),"unsupported MPS syntax");
                reading.end=Clock::now();
                load=elapsed(t);
                context.begin=Clock::now();
                cuda_ok(cudaFree(nullptr));
                context.end=Clock::now();
            }
            problem=std::make_unique<Problem>(reader.f);
            const auto &f=reader.f;
            const auto &a=f.cards;
            const auto &at=a.AT;
            if(auto c=ihpr_console::active){
                c->family=f.nd?"Convex QCQP":f.nq?"Convex QP":"LP";
                c->quadratic=f.nq!=0;
                c->original={(long long)at.ncol,(long long)at.nrow,(long long)at.nnz,(long long)problem->p.Q.nnz};
                c->clock=&problem->timing;
            }
#include "../presolve/unit_screen.inc.cu"
            point=gd::point(memory,problem->p,true);
            gate=std::make_unique<Monitor>(*problem);
            cuda_ok(cudaDeviceSynchronize());
            // Disjoint wall attribution. CUDA initialization that finished
            // before the reader is already included in load.
            setup=elapsed(t)-load;
        }
    }
};
