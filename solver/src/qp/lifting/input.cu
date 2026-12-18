// File cards -> canonical GPU CSR -> public Lorentz lift. No numerical data
// leave the GPU. Host receives only dimensions, allocation sizes and status.
#include "../state/model.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cmath>
namespace gd {
namespace {
using Key=unsigned long long;
constexpr Key discard=~Key(0);
__device__ Key key(size_t i,size_t j){return (Key(i)<<32)|Key(j);}
__global__ void from_cards(size_t nc,const CCCard *in,bool triangle,
                            Key *keys,double *a,int *bad){
    size_t i=idx();if(i>=nc)return;
    auto t=in[i];
    bool drop=t.value==0;
    if(!isfinite(t.value))atomicExch(bad,1);
    keys[i]=drop?discard:key(t.row,t.col);a[i]=t.value;
    if(triangle){
        keys[i+nc]=(drop||t.row==t.col)?discard:key(t.col,t.row);
        a[i+nc]=t.value;
    }
}
__global__ void from_transpose(Mat src,Key *keys,double *values){
    size_t r=idx();
    if(r>=src.nrow)return;
    for(size_t t=src.row_ptr[r];t<src.row_ptr[r+1];++t){
        keys[t]=key(src.col_ind[t],r);values[t]=src.values[t];
    }
}
__device__ size_t lower(const Key *keys,size_t n,Key value){
    size_t a=0;
    while(a<n){
        size_t mid=(a+n)/2;
        if(keys[mid]<value)a=mid+1;else n=mid;
    }
    return a;
}
__global__ void row_pointers(Mat m,const Key *keys,size_t length){
    size_t i=idx();
    if(i<=m.nrow)m.row_ptr[i]=lower(keys,length,key(i,0));
}
__global__ void entries(Mat m,const Key *keys,int *bad){
    size_t i=idx();
    if(i>=m.nnz)return;
    Key k=keys[i];
    if(k==discard||(k>>32)>=m.nrow||uint32_t(k)>=m.ncol||
       (i&&keys[i-1]==k)||!isfinite(m.values[i]))atomicExch(bad,1);
    m.col_ind[i]=uint32_t(k);
}
// The reader supplies a column compressed matrix. Its ordering
// can differ from canonical AT. Only keep it after checking every
// index and strictly increasing order on the GPU. The A construction
// already checks duplicates, index range and finite values.
__global__ void sorted_rows(Mat a,int *unsorted){
    const size_t i=idx();
    if(i>=a.nrow)return;
    for(size_t t=a.row_ptr[i]+1;t<a.row_ptr[i+1];++t)
        if(a.col_ind[t-1]>=a.col_ind[t]){atomicExch(unsorted,1);return;}
}
__global__ void validate_q(Mat q,bool full,int *bad){
    // A triangular card already produced both symmetric entries. Duplicates
    // are rejected in assemble. Only a full matrix needs a mirror lookup.
    size_t i=idx();
    if(i>=q.nrow)return;
    if(!full){
        size_t h=position(q,i,i);
        if(h!=SIZE_MAX&&q.values[h]<0)atomicExch(bad,1);
        return;
    }
    for(size_t t=q.row_ptr[i];t<q.row_ptr[i+1];++t){
        size_t j=q.col_ind[t];
        if(i==j){if(q.values[t]<0)atomicExch(bad,1);}
        else{
            size_t s=position(q,j,i);
            if(s==SIZE_MAX||q.values[s]!=q.values[t])atomicExch(bad,1);
        }
    }
}
Mat assemble(Pool &keep,size_t rows,size_t cols,size_t length,Key *key_in,double *val_in,
             bool dropping,int *bad){
    if(!length)return keep.matrix(rows,cols,0);
    require(length<INT_MAX && rows<INT_MAX && cols<INT_MAX,"input size");
    Pool work;
    auto keys=work.alloc<Key>(length);
    auto values=keep.alloc<double>(length);
    size_t bytes=0;
    // When forming a transpose the input order is increasing source row,
    // i.e. already sorted by the secondary key. CUB radix sort is stable.
    // In a raw card sort keep the secondary key and the all-ones sentinel.
    int bits=0;
    for(size_t n=rows;n;n>>=1)++bits;
    auto sort=[&](void *space){
        cuda_ok(cub::DeviceRadixSort::SortPairs(space,bytes,key_in,keys,val_in,values,
                                                int(length),dropping?0:32,32+bits));
    };
    sort(nullptr);sort(work.alloc<char>(bytes));
    Mat m{rows,cols,length,keep.alloc<size_t>(rows+1),nullptr,values,0};
    row_pointers<<<blocks(rows+1),256>>>(m,keys,length);
    if(dropping)m.nnz=read_control(m.row_ptr+rows);
    m.col_ind=keep.alloc<size_t>(m.nnz);
    if(m.nnz)entries<<<blocks(m.nnz),256>>>(m,keys,bad);
    cuda_ok(cudaGetLastError());
    return m;
}
Mat transpose(Pool &keep,Mat src,int *bad){
    Pool work;
    auto keys=work.alloc<Key>(src.nnz);
    auto v=work.alloc<double>(src.nnz);
    if(src.nnz)from_transpose<<<blocks(src.nrow),256>>>(src,keys,v);
    return assemble(keep,src.ncol,src.nrow,src.nnz,keys,v,false,bad);
}
Mat from_file(Pool &keep,size_t rows,size_t cols,size_t length,const CCCard *in,
              bool triangle,int *bad){
    require(length<size_t(INT_MAX)/(1+int(triangle)),"quadratic input size");
    if(!length)return keep.matrix(rows,cols,0);
    Pool work;
    size_t total=length*(1+int(triangle));
    auto keys=work.alloc<Key>(total);
    auto v=work.alloc<double>(total);
    from_cards<<<blocks(length),256>>>(length,in,triangle,keys,v,bad);
    return assemble(keep,rows,cols,total,keys,v,true,bad);
}
struct Count {
    size_t q,d,c,l;
    __device__ __host__ Count operator+(const Count &b)const{
        return {q+b.q,d+b.d,c+b.c,l+b.l};
    }
};
__global__ void mark_rows(Mat a,Mat d,const double *al,const double *au,Count *table,int *bad){
    size_t i=idx();
    if(i==a.nrow){table[i]={};return;}
    if(i>a.nrow)return;
    size_t len=d.row_ptr[i+1]-d.row_ptr[i];
    if(!len){table[i]={0,0,0,a.row_ptr[i+1]-a.row_ptr[i]};return;}
    size_t c=0;
    if(isfinite(al[i])==isfinite(au[i]))atomicExch(bad,1);
    for(size_t j=a.row_ptr[i];j<a.row_ptr[i+1];j++)c+=a.values[j]!=0;
    table[i]={1,len,c,0};
}
__global__ void lift(Model p,Mat a,Mat diag,const double *al,const double *au,const Count *before,
                     Count count,int *owner,int *seen,int *conflict,int *bad){
    size_t i=idx();
    if(i>=a.nrow)return;
    auto t=before[i];
    auto &q=p.qc;
    size_t m=a.nrow-count.q,r=i-t.q;
    if(before[i+1].q==t.q){
        p.AL[r]=al[i];p.AU[r]=au[i];p.A.row_ptr[r]=t.l;
        size_t k=t.l;
        for(size_t j=a.row_ptr[i];j<a.row_ptr[i+1];++j){
            p.A.col_ind[k]=a.col_ind[j];p.A.values[k++]=a.values[j];
        }
        return;
    }
    const size_t h=m+2*t.q+t.d, nnz=before[i+1].c-t.c, base=count.l+2*t.c+t.d;
    double sign=isfinite(au[i])?1.:-1.;
    double offset=sign==1.?-au[i]:al[i];
    q.offset[t.q]=offset;q.cone_ptr[t.q]=h-m;p.row_cone_offsets[t.q]=h;
    q.linear.row_ptr[t.q]=t.c;q.diagonal.row_ptr[t.q]=t.d;
    for(size_t head=0;head<2;++head){
        p.AL[h+head]=-INFINITY;p.AU[h+head]=INFINITY;
        p.soc_rhs[h+head]=offset+(head?1.:-1.);
        p.A.row_ptr[h+head]=base+head*nnz;
        owner[h+head-m]=int(t.q);
    }
    size_t nc=0;
    for(size_t j=a.row_ptr[i];j<a.row_ptr[i+1];++j){
        if(!a.values[j])continue;
        size_t v=a.col_ind[j];
        double w=sign*a.values[j];
        q.linear.col_ind[t.c+nc]=p.A.col_ind[base+nc]=p.A.col_ind[base+nnz+nc]=v;
        q.linear.values[t.c+nc]=w;
        p.A.values[base+nc]=p.A.values[base+nnz+nc]=-w;
        ++nc;
    }
    for(size_t j=diag.row_ptr[i];j<diag.row_ptr[i+1];++j){
        size_t k=j-diag.row_ptr[i],v=diag.col_ind[j];
        double value=(2.*sign)*diag.values[j];
        if(!(value>0.)||!isfinite(value))atomicExch(bad,1);
        if(atomicExch(seen+v,1))atomicExch(conflict,1);
        size_t b=base+2*nnz+k;
        q.diagonal.col_ind[t.d+k]=p.A.col_ind[b]=v;
        q.diagonal.values[t.d+k]=value;
        p.A.values[b]=__dmul_rn(0x1.6a09e667f3bcdp+0,__dsqrt_rn(value));
        p.A.row_ptr[h+2+k]=b;
        p.AL[h+2+k]=-INFINITY;p.AU[h+2+k]=INFINITY;
        owner[h+2+k-m]=int(t.q);
    }
    if(t.q+1==count.q){
        q.linear.row_ptr[count.q]=count.c;
        q.diagonal.row_ptr[count.q]=count.d;
        q.cone_ptr[count.q]=q.cone_dim;
        p.row_cone_offsets[count.q]=p.A.nrow;
        p.A.row_ptr[p.A.nrow]=p.A.nnz;
    }
}
} // namespace

Problem::Problem(const CCFile &file){
    const Model &f=file.cards;
    const auto &cols=f.AT;
    const size_t n=cols.nrow,m=cols.ncol;
    require(n && n<INT_MAX && m<INT_MAX && cols.nnz<INT_MAX,"invalid file dimensions");
    Pool work,quadratic,constraints;
    p.obj_constant=f.obj_constant;
    timing.uploading();
    p.c=data.upload(f.c,n);p.l=data.upload(f.l,n);p.u=data.upload(f.u,n);
    auto al=data.upload(f.AL,m),au=data.upload(f.AU,m);
    auto qcards=quadratic.upload(file.Q,file.nq);
    auto dcards=constraints.upload(file.D,file.nd);
    auto &store=file.nd?work:data;
    Mat at{n,m,cols.nnz,store.upload(cols.row_ptr,n+1),store.upload(cols.col_ind,cols.nnz),
                                 store.upload(cols.values,cols.nnz),0};
    cuda_ok(cudaDeviceSynchronize());
    timing.uploaded();
    // Sorting, canonicalization, transposition and lifting are solver work.
    auto *bad=work.alloc<int>(1,true);
    p.Q=from_file(data,n,n,file.nq,qcards,!file.full,bad);
    quadratic.clear();
    if(p.Q.nnz)validate_q<<<blocks(n),256>>>(p.Q,file.full,bad);
    int *unsorted=nullptr;
    if(!file.nd){
        unsorted=work.alloc<int>(1,true);
        sorted_rows<<<blocks(n),256>>>(at,unsorted);
        cuda_ok(cudaGetLastError());
    }
    Mat a=transpose(file.nd?work:data,at,bad);
    if(!file.nd){p.A=a;p.AL=al;p.AU=au;}
    else{
        Mat d=from_file(work,m,n,file.nd,dcards,false,bad);
        constraints.clear();
        auto count=work.alloc<Count>(m+1);
        mark_rows<<<blocks(m+1),256>>>(a,d,al,au,count,bad);
        size_t size=0;
        auto scan=[&](void *temp){
            cuda_ok(cub::DeviceScan::ExclusiveSum(temp,size,count,count,int(m+1)));
        };
        // Initialize the entire tile-state scratch. CUB can speculatively
        // read payload words while waiting for the corresponding flag.
        scan(nullptr);scan(work.alloc<char>(size,true));
        Count total=read_control(count+m);
        require(total.q>0 && total.q<=m && total.d<=file.nd,"unhandled quadratic constraints");
        const size_t height=m+total.q+total.d;
        auto &q=p.qc;
        p.A=data.matrix(height,n,total.l+2*total.c+total.d);
        p.AL=data.alloc<double>(height);p.AU=data.alloc<double>(height);
        p.soc_rhs=data.alloc<double>(height,true);
        p.num_row_cones=q.count=total.q;
        p.row_cone_offsets=data.alloc<size_t>(total.q+1);
        q.cone_dim=2*total.q+total.d;
        q.linear=data.matrix(total.q,n,total.c);
        q.diagonal=data.matrix(total.q,n,total.d);
        q.offset=data.alloc<double>(total.q);
        q.cone_ptr=data.alloc<size_t>(total.q+1);
        q.lifted_from_diagonal=1;
        cone=data.alloc<int>(q.cone_dim);
        int *seen=work.alloc<int>(n,true),*conflict=work.alloc<int>(1,true);
        lift<<<blocks(m),256>>>(p,a,d,al,au,count,total,cone,seen,conflict,bad);
        q.disjoint_quadratic_support=!read_control(conflict);
    }
    cuda_ok(cudaGetLastError());
    require(!read_control(bad),"invalid model or unsupported Q/QC cards");
    p.AT=unsorted&&!read_control(unsorted)?at:transpose(data,p.A,bad);
    require(!read_control(bad),"invalid transpose");
    h2d=work.uploaded+data.uploaded+(file.nq+file.nd)*sizeof(CCCard);
}
}
