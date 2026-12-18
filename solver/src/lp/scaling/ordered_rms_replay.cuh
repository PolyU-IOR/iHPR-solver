// Included inside structure_rms after its elementary kernels and Matrix view.
// Predictions schedule exact work; only a bit-identical starting state may
// select a precomputed chunk. Every miss executes the original ordered loop.
#pragma once
namespace ordered_replay {
constexpr int threshold=ordered_long_row_threshold,chunk_size=128,guesses=256,radius=guesses/2;
constexpr std::size_t memory_budget=256ull*1024*1024;
struct Sequence {
    std::int64_t start,length;
    int row,side,offset,chunk_begin,chunk_count,node;
};
struct Chunk {int begin,end,sequence;};
struct Term {double value;int segment,active;};
struct LogAdd {
    __device__ Term operator()(Term a,Term b)const {
        if(a.segment!=b.segment)return b;
        return {add_log(a.value,b.value),b.segment,0};
    }
};
struct Maximum {
    __device__ Term operator()(Term a,Term b)const {
        return a.segment!=b.segment?b:Term{fmax(a.value,b.value),b.segment,0};
    }
};
struct Buffer {
    void*p=nullptr;
    void reset()noexcept{if(p)cudaFree(p);p=nullptr;}
    ~Buffer(){reset();}
    Buffer()=default;Buffer(const Buffer&)=delete;Buffer&operator=(const Buffer&)=delete;
    bool allocate(std::size_t bytes) {
        const auto status=cudaMalloc(&p,std::max<std::size_t>(bytes,1));
        if(status==cudaErrorMemoryAllocation) {
            if(cudaPeekAtLastError()==status)(void)cudaGetLastError();return false;
        }
        CUDA_CHECK(status);return true;
    }
};
__global__ void collect(Matrix a,int side,int n,int*count,Sequence*sequences) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.rows)return;
    const auto begin=a.start(i),length=a.end(i)-begin;
    if(length>=threshold) {
        const int slot=atomicAdd(count,1);
        if(sequences)sequences[slot]={begin,length+1,i,side,0,0,0,side==0?n+i:i};
    }
}
__global__ void prepare(int size,int count,const Sequence*seq,Matrix a,Matrix at,int m,int n,
                        const double*al,const double*au,const double*c,const double*tr,const double*td,
                        const double*aug,const double*r,const double*d,bool pc,Term*terms) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=size)return;
    int lo=0,hi=count;
    while(lo+1<hi){const int mid=(lo+hi)/2;if(seq[mid].offset<=k)lo=mid;else hi=mid;}
    const Sequence s=seq[lo];const int local=k-s.offset;
    bool active=false;double current=-INFINITY;
    if(s.side==2) {
        if(!pc) {
            const bool row=local<m;const int i=row?local:local-m;
            const double edge=row?row_b(al,au,i):fabs(c[i]);active=edge!=0.;
            if(active)current=log(edge)-(row?tr[i]:td[i])-aug[row?n+i:i]-aug[m+n];
        }
    } else {
        const bool row=s.side==0;const Matrix mat=row?a:at;const int i=s.row;
        if(local+1<s.length) {
            const auto index=s.start+local;const double value=mat.value[index];active=value!=0.;
            if(active) {
                const int j=mat.col(index);
                if(pc)current=log(fabs(value))-(row?tr[i]:td[i])-(row?td[j]:tr[j])-(row?r[i]:d[i])-(row?d[j]:r[j]);
                else current=log(fabs(value))-(row?tr[i]+td[j]:td[i]+tr[j])-aug[s.node]-aug[row?j:n+j];
            }
        } else if(!pc) {
            const double edge=row?row_b(al,au,i):fabs(c[i]);active=edge!=0.;
            if(active)current=log(edge)-(row?tr[i]:td[i])-aug[s.node]-aug[m+n];
        }
    }
    terms[k]={active?(pc?current:2.*current):-INFINITY,lo,active?1:0};
}
__global__ void candidates(int count,const Chunk*chunks,const Sequence*seq,const Term*terms,
                           const Term*predicted,double*table,int*degrees) {
    const int chunk=blockIdx.x,lane=threadIdx.x;if(chunk>=count)return;
    const Chunk c=chunks[chunk];const Sequence s=seq[c.sequence];
    const double prediction=c.begin==s.offset?-INFINITY:predicted[c.begin-1].value;
    if(!isfinite(prediction)&&lane)return;
    const auto guess_bits=static_cast<unsigned long long>(__double_as_longlong(prediction))+lane-radius;
    double value=isfinite(prediction)?__longlong_as_double(static_cast<long long>(guess_bits)):prediction;
    int degree=0;
    for(int k=c.begin;k<c.end;++k)if(terms[k].active){value=add_log(value,terms[k].value);++degree;}
    table[static_cast<std::size_t>(chunk)*guesses+lane]=value;
    if(lane==0)degrees[chunk]=degree;
}
__global__ void finish(int count,const Sequence*seq,const Chunk*chunks,const Term*terms,
                       const Term*predicted,const double*table,const int*degrees,double*out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    const Sequence s=seq[i];double value=-INFINITY,degree=0.;
    for(int chunk=s.chunk_begin;chunk<s.chunk_begin+s.chunk_count;++chunk) {
        const Chunk c=chunks[chunk];const double prediction=c.begin==s.offset?-INFINITY:predicted[c.begin-1].value;
        int lane=-1;
        if(!isfinite(prediction)){if(__double_as_longlong(value)==__double_as_longlong(prediction))lane=0;}
        else if(isfinite(value)) {
            const auto diff=static_cast<unsigned long long>(__double_as_longlong(value))-static_cast<unsigned long long>(__double_as_longlong(prediction))+radius;
            if(diff<guesses)lane=static_cast<int>(diff);
        }
        if(lane>=0)value=table[static_cast<std::size_t>(chunk)*guesses+lane];
        else for(int k=c.begin;k<c.end;++k)if(terms[k].active)value=add_log(value,terms[k].value);
        degree+=degrees[chunk];
    }
    out[s.node]=.25*(value-log(fmax(degree,1.)));
}
__global__ void pc_terms(int size,const Sequence*seq,Term*terms,const Term*maximum) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=size)return;
    Term t=terms[k];const Sequence s=seq[t.segment];
    const double high=maximum[s.offset+s.length-1].value;
    if(t.active&&isfinite(high))terms[k].value=exp(t.value-high);
}
__global__ void pc_finish(int count,const Sequence*seq,const Term*terms,const Term*maximum,double*ur,double*ud) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    const Sequence s=seq[i];if(s.side==2)return;
    const double high=maximum[s.offset+s.length-1].value;double sum=0.;
    if(isfinite(high))for(int k=s.offset;k<s.offset+s.length;++k)if(terms[k].active)sum+=terms[k].value;
    const double lsum=isfinite(high)?high+log(sum):-INFINITY;
    (s.side==0?ur:ud)[s.row]=.5*lsum;
}
struct Plan {
    Buffer device_sequences,device_chunks,term_buffer,prefix_buffer,table_buffer,degree_buffer,temporary;
    int sequence_count=0,chunk_count=0,size=0;std::size_t scan_bytes=0;bool enabled=false;
    Sequence*seq()const{return static_cast<Sequence*>(device_sequences.p);}
    Chunk*chunks()const{return static_cast<Chunk*>(device_chunks.p);}
    Term*terms()const{return static_cast<Term*>(term_buffer.p);}
    Term*prefix()const{return static_cast<Term*>(prefix_buffer.p);}
    explicit Plan(Matrix a,Matrix at,int m,int n,bool use) {
        if(!use||m+n<threshold)return;
        try {initialize(a,at,m,n);}catch(const std::bad_alloc&){}
        // Release partial optional allocations before entering the fallback.
        // Required augmented-state storage is allocated before this plan.
        if(!enabled){temporary.reset();degree_buffer.reset();table_buffer.reset();prefix_buffer.reset();term_buffer.reset();device_chunks.reset();device_sequences.reset();}
    }
    void initialize(Matrix a,Matrix at,int m,int n) {
        Buffer count;if(!count.allocate(sizeof(int)))return;
        CUDA_CHECK(cudaMemset(count.p,0,sizeof(int)));
        collect<<<blocks(m),threads>>>(a,0,n,static_cast<int*>(count.p),nullptr);
        collect<<<blocks(n),threads>>>(at,1,n,static_cast<int*>(count.p),nullptr);
        int selected=0;CUDA_CHECK(cudaMemcpy(&selected,count.p,sizeof(int),cudaMemcpyDeviceToHost));
        std::vector<Sequence>host(static_cast<std::size_t>(selected)+1);
        if(host.size()*sizeof(Sequence)>memory_budget)return;
        if(!device_sequences.allocate(host.size()*sizeof(Sequence)))return;
        CUDA_CHECK(cudaMemset(count.p,0,sizeof(int)));
        collect<<<blocks(m),threads>>>(a,0,n,static_cast<int*>(count.p),seq());
        collect<<<blocks(n),threads>>>(at,1,n,static_cast<int*>(count.p),seq());
        if(selected)CUDA_CHECK(cudaMemcpy(host.data(),seq(),selected*sizeof(Sequence),cudaMemcpyDeviceToHost));
        std::sort(host.begin(),host.begin()+selected,[](const Sequence&a,const Sequence&b){return a.side<b.side||(a.side==b.side&&a.row<b.row);});
        host.back()={0,static_cast<std::int64_t>(m)+n,0,2,0,0,0,m+n};
        std::int64_t total=0,total_chunks=0;
        for(auto&s:host){total+=s.length;total_chunks+=(s.length+chunk_size-1)/chunk_size;}
        if(total>INT_MAX||total_chunks>INT_MAX)return;
        const std::size_t estimated=host.size()*sizeof(Sequence)+total_chunks*(sizeof(Chunk)+sizeof(int)+guesses*sizeof(double))+2*total*sizeof(Term);
        if(estimated>memory_budget)return;
        size=static_cast<int>(total);chunk_count=static_cast<int>(total_chunks);sequence_count=static_cast<int>(host.size());
        std::vector<Chunk>layout;layout.reserve(chunk_count);int offset=0;
        for(int i=0;i<sequence_count;++i){
            auto&s=host[i];s.offset=offset;s.chunk_begin=static_cast<int>(layout.size());
            for(int begin=offset;begin<offset+s.length;begin+=chunk_size)layout.push_back({begin,static_cast<int>(std::min<std::int64_t>(offset+s.length,begin+chunk_size)),i});
            s.chunk_count=static_cast<int>(layout.size())-s.chunk_begin;offset+=static_cast<int>(s.length);
        }
        if(!device_chunks.allocate(layout.size()*sizeof(Chunk))||!term_buffer.allocate(size*sizeof(Term))||
           !prefix_buffer.allocate(size*sizeof(Term))||!table_buffer.allocate(static_cast<std::size_t>(chunk_count)*guesses*sizeof(double))||
           !degree_buffer.allocate(chunk_count*sizeof(int)))return;
        std::size_t sum_bytes=0,max_bytes=0;
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr,sum_bytes,terms(),prefix(),LogAdd{},size));
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr,max_bytes,terms(),prefix(),Maximum{},size));
        scan_bytes=std::max(sum_bytes,max_bytes);
        if(scan_bytes>memory_budget-estimated||!temporary.allocate(scan_bytes))return;
        CUDA_CHECK(cudaMemcpy(seq(),host.data(),host.size()*sizeof(Sequence),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(chunks(),layout.data(),layout.size()*sizeof(Chunk),cudaMemcpyHostToDevice));
        enabled=true;
    }
    void augmented(Matrix a,Matrix at,int m,int n,const double*al,const double*au,const double*c,
                   const double*tr,const double*td,const double*aug,double*out) {
        prepare<<<blocks(size),threads>>>(size,sequence_count,seq(),a,at,m,n,al,au,c,tr,td,aug,nullptr,nullptr,false,terms());
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(temporary.p,scan_bytes,terms(),prefix(),LogAdd{},size));
        candidates<<<chunk_count,guesses>>>(chunk_count,chunks(),seq(),terms(),prefix(),static_cast<double*>(table_buffer.p),static_cast<int*>(degree_buffer.p));
        finish<<<blocks(sequence_count),threads>>>(sequence_count,seq(),chunks(),terms(),prefix(),static_cast<double*>(table_buffer.p),static_cast<int*>(degree_buffer.p),out);
    }
    void pc(Matrix a,Matrix at,int m,int n,const double*al,const double*au,const double*c,
            const double*tr,const double*td,const double*r,const double*d,double*ur,double*ud) {
        prepare<<<blocks(size),threads>>>(size,sequence_count,seq(),a,at,m,n,al,au,c,tr,td,nullptr,r,d,true,terms());
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(temporary.p,scan_bytes,terms(),prefix(),Maximum{},size));
        pc_terms<<<blocks(size),threads>>>(size,seq(),terms(),prefix());
        pc_finish<<<blocks(sequence_count),threads>>>(sequence_count,seq(),terms(),prefix(),ur,ud);
    }
};
} // namespace ordered_replay
