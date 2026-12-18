        // Both tasks only read the input. Defer speculative work on the QR path.
        if(automatic){
            auto policy=qr||nt<2?std::launch::deferred:std::launch::async;
            if(graph.ptr.empty())border=std::async(policy,[&]{return Border(data);});
            else pattern=std::async(policy,[&]{return Pattern(data,graph);});
        }
