struct Capture {
    cudaStream_t stream{};
    cudaGraphExec_t program{};
    ~Capture(){if(program)cudaGraphExecDestroy(program);if(stream)cudaStreamDestroy(stream);}
    template<class F> void run(F work){
        if(!program){
            cuda_ok(cudaStreamCreate(&stream));
            cuda_ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            work(stream);
            cudaGraph_t graph{};
            cuda_ok(cudaStreamEndCapture(stream,&graph));
            auto rc=cudaGraphInstantiate(&program,graph,0);
            cudaGraphDestroy(graph);cuda_ok(rc);
        }
        cuda_ok(cudaGraphLaunch(program,stream));
    }
};
