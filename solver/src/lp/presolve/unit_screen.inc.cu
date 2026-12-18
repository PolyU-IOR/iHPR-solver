    if(ihpr_time::certificate&&model->A&&model->A->rowPtr&&
       ihpr_certify::eligible(model->n,model->m,model->A->numElements)){
        using ihpr_certify::Bounds;
        auto &w=*ihpr_time::certificate;
        w=ihpr_certify::screen(model->n,model->m,model->c,
            [&](size_t j){return Bounds{model->l[j],model->u[j]};},
            [&](size_t i){return Bounds{model->AL[i],model->AU[i]};},
            [&](auto emit){
                auto a=model->A;
                for(int i=0;i<model->m;++i)
                    for(int k=a->rowPtr[i];k<a->rowPtr[i+1];++k)emit(i,a->colIndex[k],a->value[k]);
            },[](auto&){});
        if(ihpr_certify::found(w)){
            w.tolerance=tol;
            std::strcpy(terminal.result.status,ihpr_certify::status(w));
            ihpr_device::checked(cudaDeviceSynchronize());
            ihpr_time::recovered();
            return true;
        }
    }
