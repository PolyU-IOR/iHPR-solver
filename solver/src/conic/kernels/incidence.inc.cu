__global__ void directed_edges(const Edge *e,int nnz,int *row,int *src,bool dual){
    int i=tid();if(i>=nnz)return;
    row[i]=dual?e[i].row:e[i].col;src[i]=i;
}
__global__ void gather_graph(Model p,const Edge *e,int nnz,const int *row,const int *src,bool dual){
    int i=tid();
    int base=dual?nnz:0;
    if(i<=(dual?p.N-p.n:p.n)){
        int k=dual?p.n+i:i;
        int l=0,r=nnz;
        while(l<r){int j=l+(r-l)/2;if(row[j]<k)l=j+1;else r=j;}
        p.ptr[k]=base+l;
    }
    if(i<nnz){
        Edge x=e[src[i]];
        p.col[base+i]=dual?x.col:x.row;p.val[base+i]=x.value;
    }
}
inline void build_graph(Model& p,const Data& a,Pool& pool,ihpr_time::Phases *timer){
    Pool tmp;
    int nnz=int(a.edges.size()),n=2*nnz;
    if(!n){
        if(timer){cuda_ok(cudaDeviceSynchronize());timer->uploaded();}
        p.ptr=pool.alloc<int>(p.N+1,true);
        return;
    }
    auto edges=copy(tmp,a.edges);
    if(timer){cuda_ok(cudaDeviceSynchronize());timer->uploaded();}
    p.ptr=pool.alloc<int>(p.N+1,true);
    p.col=pool.alloc<int>(n);p.val=pool.alloc<double>(n);
    // CBF edges are bipartite. Stable sorts of the two disjoint row
    // ranges reuse one set of buffers and preserve duplicate order.
    auto row=tmp.alloc<int>(nnz),sorted=tmp.alloc<int>(nnz),src=tmp.alloc<int>(nnz),idx=tmp.alloc<int>(nnz);
    size_t bytes=0;
    int bits=0;for(int u=p.N-1;u;u>>=1)bits++;
    auto sort=[&](void *q,bool dual){
        cub::DoubleBuffer<int> keys(row,sorted),values(src,idx);
        if(q)directed_edges<<<blocks(nnz),B>>>(edges,nnz,row,src,dual);
        cuda_ok(cub::DeviceRadixSort::SortPairs(q,bytes,keys,values,nnz,0,bits));
        if(q)gather_graph<<<blocks(std::max(p.N+1,nnz)),B>>>(p,edges,nnz,keys.Current(),values.Current(),dual);
    };
    sort(nullptr,false);
    auto scratch=tmp.alloc<char>(bytes);
    sort(scratch,false);sort(scratch,true);
}
