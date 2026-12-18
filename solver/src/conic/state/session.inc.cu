    auto reader=std::async(std::launch::async,[&](){
        omp_set_num_threads(std::max(1,nt-1));
        reading.begin=Clock::now();
        auto a=read_cbf(file);
        reading.end=Clock::now();
        read=elapsed(start);
        // Build sparse incidence lists while the CUDA context starts.
        // Wide models use a device sort and the dense border test.
        preparing.begin=Clock::now();
        bool wide=a.edges.size()>=size_t(a.size())*8;
        Graph graph(a,nullptr,!automatic||wide);
        preparing.end=Clock::now();
        return std::pair{std::move(a),std::move(graph)};
    });
    context.begin=Clock::now();
    cuda_ok(cudaFree(nullptr));
    context.end=Clock::now();
    auto input=reader.get();
    auto &data=input.first;
    auto &graph=input.second;
    ihpr_time::Phases timing;
    Pool pool;
    Model p=upload(data,graph,pool,false,&timing);
    console.original={data.m,data.n,(long long)data.edges.size()};
    console.clock=&timing;console.dispatch=preparing.seconds();
    Report report;
    std::vector<double> direction;
    ray::Proof proof{};
