// Independent CUDA vector replay. The host only loads files, moves data,
// launches kernels and serializes the completed device receipt.
#include "../../src/qp/state/model.cuh"
#include "bins.cuh"
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <vector>

namespace replay {
using Matrix=HPRQPMatrixCSR;
using Model=HPRQPModel;
enum Peak {
    C_NORM,Q_NORM,AT_NORM,RAW_AT_NORM,STATIONARITY,RAW_STATIONARITY,
    PHI_ABS,PHI_REL,RAW_PHI_REL,NORMAL_ABS,NORMAL_REL,BOUND_ERR,
    LINEAR_B,LINEAR_AX,LINEAR_ERR,CONE_B,CONE_AX,CONE_ERR,POLAR_ERR,
    QC_ERR,QC_COMP,QC_REL,COMP_REL,PEAKS
};
enum Term { QUADRATIC, LINEAR_COST, BOX_VALUE, INTERVAL_VALUE, CONE_VALUE, QC_VALUE, TERMS };
enum Objective { P,D,D_RAW,DIFF,DIFF_RAW,OFFSET_P,OBJECTIVES };
enum Field {
    TOL,ETA_GAP,ETA_P,ETA_D,STOP,PRIMAL,DUAL,OBJECTIVE,OFFSET,
    DIRECT_GAP,DIRECT_P,DIRECT_D,DIRECT_QC,DIRECT_COMP,DIRECT_STOP,DIRECT_DUAL,
    R_PHI,R_PHI_INF,R_K,R_K_INF,DIRECT_R_PHI,BOX_VIOL,ROW_VIOL,CONE_VIOL,
    POLAR_VIOL,PRIMAL_VIOL,STATIONARY_INF,QC_VIOL,COMPLEMENTARITY,FIELDS
};
constexpr const char *names[]={
    "tol","eta_gap","eta_p","eta_d","stop","primal","dual","objective","offset",
    "direct_gap","direct_p","direct_d","direct_qc","direct_comp","direct_stop","direct_dual",
    "r_phi","r_phi_inf","r_k","r_k_inf","direct_r_phi","box_violation_inf",
    "linear_violation_inf","cone_violation_inf","cone_dual_violation_inf",
    "primal_violation_inf","stationarity_inf","qc_violation_inf","complementarity_inf"
};
static_assert(sizeof(names)/sizeof(names[0])==FIELDS);
struct Stats {
    unsigned fault,domain;
    Word peak[PEAKS];
    __device__ void record(Peak k,double v) { maximum(peak+k,v,&fault); }
    __device__ double get(Peak k) const { return __longlong_as_double(Signed(peak[k])); }
};
struct Receipt {
    unsigned fault;
    bool pass,direct_pass,box_domain,bound_domain,row_domain,cone_domain,lambda_domain;
    double value[FIELDS];
    bool present[FIELDS];
    __device__ void set(Field field,double number,bool active=true) {
        present[field]=active && isfinite(number);
        value[field]=number;
        if (active && !isfinite(number)) fault|=RANGE;
    }
};
struct PriceTerm { uint64_t column; double value; };
struct View {
    Model p;
    const double *x,*y,*z;
    double *ax;
    Word *scratch,*terms,*sums;
    int width;
    Stats *stats;
    double tolerance;
    const PriceTerm *tail;
    int extras;
    __device__ bool add_tail(Bins acc,size_t j) const {
        int lo=0,hi=extras;
        while (lo<hi) {
            int mid=(lo+hi)/2;
            if (tail[mid].column<j) lo=mid+1;
            else hi=mid;
        }
        if (lo==extras || tail[lo].column!=j) return false;
        do { acc.add<1>(tail[lo++].value); } while (lo<extras && tail[lo].column==j);
        return true;
    }
    __device__ size_t linear() const {
        return p.num_row_cones?p.row_cone_offsets[0]:p.A.nrow;
    }
    __device__ Bins lane(size_t j) const { return {scratch+j,width}; }
    __device__ Bins partial(Term k,size_t i) const {
        return {terms+k*DIGITS*LANES+(i%LANES),LANES};
    }
    __device__ Bins total(Objective k) const { return {sums+int(k),OBJECTIVES}; }
};
__device__ size_t index() { return size_t(blockIdx.x)*blockDim.x+threadIdx.x; }
__device__ bool valid_interval(double l,double u) {
    return l<=u && l!=CUDART_INF && u!=-CUDART_INF;
}

__global__ void inspect_vectors(View a)
{
    size_t i=index();
    const Model &p=a.p;
    if (!i) {
        if (!(a.tolerance>0 && isfinite(a.tolerance))) atomicOr(&a.stats->fault,unsigned(BAD_TOL));
        if (!isfinite(p.obj_constant) || !p.Q.ncol || p.Q.nrow!=p.Q.ncol ||
            p.A.ncol!=p.Q.ncol) atomicOr(&a.stats->fault,unsigned(BAD_MODEL));
        if (p.num_var_cones || (p.qc.count && (!p.qc.lifted_from_diagonal ||
            p.qc.count!=p.num_row_cones))) atomicOr(&a.stats->fault,unsigned(CAPABILITY));
        if (p.num_row_cones && p.row_cone_offsets[p.num_row_cones]!=p.A.nrow)
            atomicOr(&a.stats->fault,unsigned(BAD_MODEL));
    }
    if (i<p.Q.ncol) {
        if (!isfinite(a.x[i]) || !isfinite(a.z[i])) atomicOr(&a.stats->fault,unsigned(BAD_CERT));
        if (!isfinite(p.c[i]) || !valid_interval(p.l[i],p.u[i]))
            atomicOr(&a.stats->fault,unsigned(BAD_MODEL));
    }
    if (i<p.A.nrow) {
        if (!isfinite(a.y[i])) atomicOr(&a.stats->fault,unsigned(BAD_CERT));
        if (!valid_interval(p.AL[i],p.AU[i]) || (p.num_row_cones && !isfinite(p.soc_rhs[i])))
            atomicOr(&a.stats->fault,unsigned(BAD_MODEL));
        if (i>=a.linear() && (p.AL[i]!=-CUDART_INF || p.AU[i]!=CUDART_INF))
            atomicOr(&a.stats->fault,unsigned(CAPABILITY));
    }
    if (i<p.num_row_cones) {
        size_t first=p.row_cone_offsets[i],last=p.row_cone_offsets[i+1];
        if (first>=last || last>p.A.nrow) atomicOr(&a.stats->fault,unsigned(BAD_MODEL));
        if (i<p.qc.count && (!isfinite(p.qc.offset[i]) ||
            last-first!=2+p.qc.diagonal.row_ptr[i+1]-p.qc.diagonal.row_ptr[i]))
            atomicOr(&a.stats->fault,unsigned(BAD_MODEL));
    }
}

__global__ void inspect_matrix(Matrix a,Stats *stats,bool nonnegative)
{
    size_t i=index();
    if (i<a.nrow && (a.row_ptr[i]>a.row_ptr[i+1] || a.row_ptr[i+1]>a.nnz))
        atomicOr(&stats->fault,unsigned(BAD_MODEL));
    if (!i && (a.row_ptr[0] || a.row_ptr[a.nrow]!=a.nnz))
        atomicOr(&stats->fault,unsigned(BAD_MODEL));
    if (i<a.nnz && (a.col_ind[i]>=a.ncol || !isfinite(a.values[i]) ||
                   (nonnegative && a.values[i]<0)))
        atomicOr(&stats->fault,unsigned(BAD_MODEL));
}

__device__ void support(View a,size_t i,double price,double lo,double hi,Term term,Domain domain)
{
    if (price==0) return;
    double endpoint=price>0?lo:hi;
    if (isfinite(endpoint)) a.partial(term,i).add<2,true>(price,endpoint);
    else atomicOr(&a.stats->domain,unsigned(domain));
}
__device__ void row_dot(Bins acc,Matrix mat,size_t i,const double *x)
{
    for (size_t t=mat.row_ptr[i];t<mat.row_ptr[i+1];++t)
        acc.add<2>(mat.values[t],x[mat.col_ind[t]]);
}

__global__ void objective_rows(View a,size_t begin,size_t count)
{
    size_t lane=index(),i=begin+lane;
    if (lane>=count) return;
    const Matrix &q=a.p.Q;
    double x=a.x[i];
    Bins acc=a.lane(lane);
    for (size_t t=q.row_ptr[i];t<q.row_ptr[i+1];++t) {
        double v=q.values[t],other=a.x[q.col_ind[t]];
        if (q.col_ind[t]==i && v<0) atomicOr(&a.stats->fault,unsigned(BAD_MODEL));
        acc.add<2>(v,other);
        a.partial(QUADRATIC,i).add<3,true>(x,v,other,1,-1);
    }
    a.stats->record(C_NORM,a.p.c[i]);
    a.stats->record(Q_NORM,acc.number(&a.stats->fault));
    a.partial(LINEAR_COST,i).add<2,true>(x,a.p.c[i]);
    double lo=a.p.l[i],hi=a.p.u[i];
    if (x<lo || x>hi) atomicOr(&a.stats->domain,unsigned(BOX));
    a.stats->record(BOUND_ERR,x-fmin(hi,fmax(lo,x)));
    support(a,i,a.z[i],lo,hi,BOX_VALUE,BOUND_PRICE);
    // Extended points are LP-only, so the Q accumulator is empty here.
    if (a.extras && a.add_tail(acc,i)) {
        acc.add<1>(a.z[i]);
        int sign=acc.sign();
        if (x!=0 || (!(lo==0 && a.z[i]>=0 && sign>=0) &&
                     !(hi==0 && a.z[i]<=0 && sign<=0)))
            atomicOr(&a.stats->fault,unsigned(BAD_CERT));
    }
}

__global__ void constraint_rows(View a,size_t begin,size_t count)
{
    size_t lane=index(),i=begin+lane;
    if (lane>=count) return;
    Bins acc=a.lane(lane);
    row_dot(acc,a.p.A,i,a.x);
    double v=acc.number(&a.stats->fault);
    a.ax[i]=v;
    if (i>=a.linear()) {
        a.stats->record(CONE_AX,v);
        a.stats->record(CONE_B,a.p.soc_rhs[i]);
        a.partial(CONE_VALUE,i).add<2,true>(a.y[i],a.p.soc_rhs[i]);
        return;
    }
    a.stats->record(LINEAR_AX,v);
    double lo=a.p.AL[i],hi=a.p.AU[i];
    double left=-CUDART_INF,right=CUDART_INF;
    if (isfinite(hi)) {
        a.stats->record(LINEAR_B,hi);
        acc.add<1>(-hi);
        left=acc.number(&a.stats->fault);
        acc.add<1>(hi);
    }
    if (isfinite(lo)) {
        a.stats->record(LINEAR_B,lo);
        acc.add<1>(-lo);
        right=acc.number(&a.stats->fault);
    }
    a.stats->record(LINEAR_ERR,fmin(right,fmax(left,0.0)));
    // Ax - projection_K(Ax-y) = clip(y, Ax-AU, Ax-AL).
    double normal=fmin(right,fmax(left,a.y[i]));
    a.stats->record(NORMAL_ABS,normal);
    a.stats->record(NORMAL_REL,ratio(fabs(normal),1+fabs(v)));
    support(a,i,a.y[i],lo,hi,INTERVAL_VALUE,ROW_PRICE);
}

// Scatter directly from the original rows. No transpose is built or read.
// The same operation on just the interval prefix starts the QC tangent audit.
__global__ void scatter(View a,size_t begin,size_t count,bool direct)
{
    size_t i=index();
    const Matrix &mat=a.p.A;
    if (i>=(direct?a.linear():mat.nrow)) return;
    for (size_t t=mat.row_ptr[i];t<mat.row_ptr[i+1];++t) {
        size_t j=mat.col_ind[t];
        if (j>=begin && j-begin<count)
            a.lane(j-begin).add<2,true>(mat.values[t],a.y[i]);
    }
}

__global__ void tangent_scatter(View a,size_t begin,size_t count)
{
    size_t i=index();
    const auto &qc=a.p.qc;
    if (i>=qc.count) return;
    size_t r=a.p.row_cone_offsets[i];
    const Matrix &c=qc.linear,&d=qc.diagonal;
    for (size_t t=c.row_ptr[i];t<c.row_ptr[i+1];++t) {
        size_t j=c.col_ind[t];
        if (j<begin || j-begin>=count) continue;
        Bins acc=a.lane(j-begin);
        acc.add<2,true>(-a.y[r],c.values[t]);
        acc.add<2,true>(-a.y[r+1],c.values[t]);
    }
    for (size_t t=d.row_ptr[i];t<d.row_ptr[i+1];++t) {
        size_t j=d.col_ind[t];
        if (j<begin || j-begin>=count) continue;
        Bins acc=a.lane(j-begin);
        acc.add<3,true>(-a.y[r],d.values[t],a.x[j]);
        acc.add<3,true>(-a.y[r+1],d.values[t],a.x[j]);
    }
}

__global__ void adjoint_rows(View a,size_t begin,size_t count,bool direct)
{
    size_t lane=index(),j=begin+lane;
    if (lane>=count) return;
    Bins acc=a.lane(lane);
    a.stats->record(direct?RAW_AT_NORM:AT_NORM,acc.number(&a.stats->fault));
    const Matrix &q=a.p.Q;
    for (size_t t=q.row_ptr[j];t<q.row_ptr[j+1];++t)
        acc.add<2>(-q.values[t],a.x[q.col_ind[t]]);
    acc.add<1>(-a.p.c[j]);
    double grad=-acc.number(&a.stats->fault),x=a.x[j];
    double prox=fmin(x-a.p.l[j],fmax(x-a.p.u[j],grad));
    if (!direct) a.stats->record(PHI_ABS,prox);
    a.stats->record(direct?RAW_PHI_REL:PHI_REL,ratio(fabs(prox),1+fabs(x)));
    acc.add<1>(a.z[j]);
    if (a.extras) a.add_tail(acc,j);
    a.stats->record(direct?RAW_STATIONARITY:STATIONARITY,acc.number(&a.stats->fault));
}

// Infinity norm of the Euclidean Lorentz projection residual.
__device__ double cone_distance(double head,double tail_norm)
{
    return fmax(fmax(-head,0.0),0.5*tail_norm-0.5*head);
}

__global__ void cone_blocks(View a,size_t begin,size_t count)
{
    size_t lane=index(),i=begin+lane;
    if (lane>=count) return;
    size_t first=a.p.row_cone_offsets[i],end=a.p.row_cone_offsets[i+1];
    Bins polar=a.lane(lane);
    double y0=a.y[first],t=a.ax[first]-a.p.soc_rhs[first];
    double w=t-y0,primal=0,shifted=0,dual=0;
    polar.add<2>(-y0,y0);
    for (size_t k=first+1;k<end;++k) {
        double u=a.ax[k]-a.p.soc_rhs[k],v=a.y[k];
        primal=hypot(primal,u);
        shifted=hypot(shifted,u-v);
        dual=hypot(dual,v);
        polar.add<2>(v,v);
    }
    bool outside=y0<0 || polar.sign()>0;
    if (outside) atomicOr(&a.stats->domain,unsigned(POLAR));
    double violation=outside?fmax(__longlong_as_double(1LL),cone_distance(y0,dual)):0;
    a.stats->record(POLAR_ERR,violation);
    a.stats->record(CONE_ERR,cone_distance(t,primal));
    // For w in either cone, use y or Ax-rhs directly. Between them,
    // use the shorter of the primal and polar projection expressions.
    for (size_t k=first;k<end;++k) {
        double u=a.ax[k]-a.p.soc_rhs[k],v=a.y[k],residual;
        if (w>=shifted) residual=v;
        else if (w<=-shifted) residual=u;
        else {
            double direction=k==first?1:(u-v)/shifted;
            if (w>=0) residual=v+(k==first?-1:1)*(0.5*shifted-0.5*w)*direction;
            else residual=u-(0.5*shifted+0.5*w)*direction;
        }
        a.stats->record(NORMAL_ABS,residual);
        a.stats->record(NORMAL_REL,ratio(fabs(residual),1+fabs(a.ax[k])));
    }
}

__global__ void nonlinear_rows(View a,size_t begin,size_t count)
{
    size_t lane=index(),i=begin+lane;
    if (lane>=count) return;
    size_t r=a.p.row_cone_offsets[i];
    const auto &qc=a.p.qc;
    const Matrix &d=qc.diagonal;
    double y0=a.y[r],y1=a.y[r+1],price=y0+y1;
    if (price<0) atomicOr(&a.stats->domain,unsigned(NEG_LAMBDA));
    if (!isfinite(price)) atomicOr(&a.stats->fault,unsigned(RANGE));
    Bins h=a.lane(lane),value=a.partial(QC_VALUE,i);
    row_dot(h,qc.linear,i,a.x);
    value.add<2,true>(qc.offset[i],y0);
    value.add<2,true>(qc.offset[i],y1);
    for (size_t k=d.row_ptr[i];k<d.row_ptr[i+1];++k) {
        double x=a.x[d.col_ind[k]],v=d.values[k];
        h.add<3>(v,x,x,1,-1);
        value.add<4,true>(-y0,v,x,x,-1);
        value.add<4,true>(-y1,v,x,x,-1);
    }
    double scale=fmax(fabs(h.number(&a.stats->fault)),fabs(qc.offset[i]));
    h.add<1>(qc.offset[i]);
    double delta=h.number(&a.stats->fault);
    a.stats->record(QC_ERR,fmax(0.0,delta));
    a.stats->record(QC_REL,ratio(fmax(0.0,delta),1+scale));
    double comp=fabs(price*delta);
    if (!comp && price && delta) comp=__longlong_as_double(1LL);
    a.stats->record(QC_COMP,comp);
    if (price>=0) {
        double score=price>1?ratio(fabs(delta),1/price+scale):ratio(comp,1+price*scale);
        a.stats->record(COMP_REL,score);
    }
}

__global__ void combine(View a)
{
    int digit=int(index());
    if (digit>=DIGITS) return;
    Word term[TERMS]{};
    for (int k=0;k<TERMS;++k) {
        const Word *start=a.terms+(k*DIGITS+digit)*LANES;
        for (int lane=0;lane<LANES;++lane) term[k]+=start[lane];
    }
    Word primal=term[QUADRATIC]+term[LINEAR_COST];
    Word dual=term[BOX_VALUE]+term[INTERVAL_VALUE]-term[QUADRATIC];
    Word direct=dual+term[QC_VALUE];
    dual+=term[CONE_VALUE];
    Word *out=a.sums+digit*OBJECTIVES;
    out[P]=primal;
    out[D]=dual;
    out[D_RAW]=direct;
    out[DIFF]=primal-dual;
    out[DIFF_RAW]=primal-direct;
    out[OFFSET_P]=primal;
}

__device__ double normalized_gap(double diff,double primal,double dual)
{
    return ratio(fabs(diff),1+fmax(fabs(primal),fabs(dual)));
}

// Only this kernel produces the final scores and both acceptance flags.
__global__ void finish(View a,Receipt *receipt)
{
    Stats &s=*a.stats;
    Receipt &o=*receipt;
    o.fault=s.fault;
    o.box_domain=!(s.domain&BOX);
    o.bound_domain=!(s.domain&BOUND_PRICE);
    o.row_domain=!(s.domain&ROW_PRICE);
    o.cone_domain=!(s.domain&POLAR);
    o.lambda_domain=!(s.domain&NEG_LAMBDA);
    bool valid_dual=o.bound_domain && o.row_domain && o.cone_domain;
    bool domain=o.box_domain && valid_dual;
    bool qc=a.p.qc.count!=0;
    bool direct_dual=qc?(o.bound_domain && o.row_domain && o.lambda_domain):valid_dual;
    bool direct_domain=o.box_domain && direct_dual;
    double primal=a.total(P).number(&s.fault);
    double dual=a.total(D).number(&s.fault);
    double raw=qc?a.total(D_RAW).number(&s.fault):dual;
    double gap=normalized_gap(a.total(DIFF).number(&s.fault),primal,dual);
    double raw_gap=qc?normalized_gap(a.total(DIFF_RAW).number(&s.fault),primal,raw):gap;
    a.total(OFFSET_P).add<1>(a.p.obj_constant);
    double objective=a.total(OFFSET_P).number(&s.fault);
    double linear_scale=fmax(s.get(LINEAR_B),s.get(LINEAR_AX));
    double scale=fmax(linear_scale,fmax(s.get(CONE_B),s.get(CONE_AX)));
    double violation=fmax(s.get(LINEAR_ERR),s.get(CONE_ERR));
    double common=fmax(s.get(C_NORM),s.get(Q_NORM));
    double p=ratio(violation,1+scale);
    double d=ratio(s.get(STATIONARITY),1+fmax(common,s.get(AT_NORM)));
    double rp=qc?ratio(s.get(LINEAR_ERR),1+linear_scale):p;
    double rd=qc?ratio(s.get(RAW_STATIONARITY),1+fmax(common,s.get(RAW_AT_NORM))):d;
    double score=fmax(gap,fmax(p,d));
    double raw_score=fmax(fmax(raw_gap,fmax(rp,rd)),fmax(s.get(QC_REL),s.get(COMP_REL)));
    o.set(TOL,a.tolerance);
    o.set(PRIMAL,primal,o.box_domain); o.set(DUAL,dual,valid_dual);
    o.set(OBJECTIVE,objective); o.set(OFFSET,a.p.obj_constant);
    o.set(ETA_GAP,gap,domain); o.set(ETA_P,p); o.set(ETA_D,d); o.set(STOP,score,domain);
    o.set(DIRECT_GAP,raw_gap,direct_domain); o.set(DIRECT_P,rp); o.set(DIRECT_D,rd);
    o.set(DIRECT_QC,s.get(QC_REL)); o.set(DIRECT_COMP,s.get(COMP_REL),o.lambda_domain);
    o.set(DIRECT_STOP,raw_score,direct_domain); o.set(DIRECT_DUAL,raw,direct_dual);
    o.set(R_PHI,s.get(PHI_REL)); o.set(R_PHI_INF,s.get(PHI_ABS));
    o.set(R_K,s.get(NORMAL_REL)); o.set(R_K_INF,s.get(NORMAL_ABS));
    o.set(DIRECT_R_PHI,s.get(qc?RAW_PHI_REL:PHI_REL));
    o.set(BOX_VIOL,s.get(BOUND_ERR)); o.set(ROW_VIOL,s.get(LINEAR_ERR));
    o.set(CONE_VIOL,s.get(CONE_ERR)); o.set(POLAR_VIOL,s.get(POLAR_ERR));
    o.set(PRIMAL_VIOL,violation); o.set(STATIONARY_INF,s.get(STATIONARITY));
    o.set(QC_VIOL,s.get(QC_ERR)); o.set(COMPLEMENTARITY,s.get(QC_COMP));
    o.fault|=s.fault;
    o.pass=!o.fault && domain && score<=a.tolerance;
    o.direct_pass=!o.fault && direct_domain && raw_score<=a.tolerance;
}

// Host code below is limited to parsing, allocation, transfers, dispatch
// and serialization. It never evaluates model products or residuals.
struct Failure { const char *why; };
void require(bool ok,const char *why) { if (!ok) throw Failure{why}; }
void cuda(cudaError_t status)
{
    if (status!=cudaSuccess) {
        std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(status));
        throw Failure{"cuda_error"};
    }
}
struct Resources {
    Model host{};
    bool extended=false;
    std::vector<void*> allocations;
    Resources() {
        allocations.reserve(40);
    }
    ~Resources() {
        for (void *p:allocations) cudaFree(p);
    }
    template<class T> T *allocate(size_t n) {
        if (!n) return nullptr;
        require(n<=SIZE_MAX/sizeof(T),"allocation_size");
        T *ptr=nullptr;
        cuda(cudaMalloc(reinterpret_cast<void**>(&ptr),sizeof(T)*n));
        allocations.push_back(ptr);
        return ptr;
    }
    template<class T> T *upload(const T *src,size_t n) {
        if (!n) return nullptr;
        require(src!=nullptr,"missing_model_section");
        T *dest=allocate<T>(n);
        cuda(cudaMemcpy(dest,src,n*sizeof(T),cudaMemcpyHostToDevice));
        return dest;
    }
    Matrix upload_matrix(const Matrix &m) {
        // Storage bound also limits the maximum number of contributions
        // to an integer bin. No matrix values are read on the host here.
        require(m.nnz<(1ULL<<34) && m.nrow<(1ULL<<34) && m.ncol<(1ULL<<34),
                "unsupported_matrix_size");
        return {m.nrow,m.ncol,m.nnz,upload(m.row_ptr,m.nrow+1),upload(m.col_ind,m.nnz),
                upload(m.values,m.nnz),0};
    }
    Model upload_model() {
        // The raw reader's assembler has already placed all arrays on GPU.
        return host;
    }
    void certificate(View &a,const char *path) {
        static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
        std::ifstream in(path,std::ios::binary);
        require(bool(in),"certificate_open");
        uint64_t shape[2]{};
        require(bool(in.read(reinterpret_cast<char*>(shape),sizeof shape)),"certificate_header");
        if (extended) {
            require(!host.Q.nnz && !host.qc.count && !host.num_row_cones && !host.num_var_cones,
                    "extended_requires_lp");
            require(!shape[0] && shape[1]==0x3130505852504849ULL,"extended_header");
            uint64_t n=0;
            require(in.read(reinterpret_cast<char*>(shape),sizeof shape) &&
                    in.read(reinterpret_cast<char*>(&n),sizeof n) && n<=8192,"extended_shape");
            a.extras=int(n);
        }
        require(shape[0]==host.Q.ncol && shape[1]==host.A.nrow,"certificate_dimensions");
        std::vector<double> buffer;
        auto read=[&](size_t len) {
            if (!len) return static_cast<double*>(nullptr);
            buffer.resize(len);
            require(bool(in.read(reinterpret_cast<char*>(buffer.data()),std::streamsize(8*len))),
                    "certificate_truncated");
            return upload(buffer.data(),len);
        };
        a.x=read(shape[0]); a.y=read(shape[1]); a.z=read(shape[0]);
        if (a.extras) {
            static_assert(sizeof(PriceTerm)==16);
            std::vector<PriceTerm> tail(a.extras);
            require(bool(in.read(reinterpret_cast<char*>(tail.data()),sizeof(PriceTerm)*tail.size())),
                    "extended_truncated");
            uint64_t last=0;
            for (auto v:tail) {
                require(v.column>=last && v.column<shape[0] && v.value && std::isfinite(v.value),
                        "extended_term");
                last=v.column;
            }
            a.tail=upload(tail.data(),tail.size());
        }
        require(in.peek()==std::char_traits<char>::eof() && in.eof() && !in.bad(),"certificate_trailing");
    }
};

int blocks(size_t n) { return int((n+THREADS-1)/THREADS); }
void inspect(View a)
{
    size_t max_count=std::max({a.p.Q.ncol,a.p.A.nrow,a.p.num_row_cones,size_t(1)});
    inspect_vectors<<<blocks(max_count),THREADS>>>(a);
    auto matrix=[&](const Matrix &v,bool check_sign=false) {
        size_t len=std::max({v.nrow,v.nnz,size_t(1)});
        inspect_matrix<<<blocks(len),THREADS>>>(v,a.stats,check_sign);
    };
    matrix(a.p.Q); matrix(a.p.A);
    if (a.p.qc.count) { matrix(a.p.qc.linear); matrix(a.p.qc.diagonal,true); }
    cuda(cudaGetLastError());
    unsigned fault=0;
    cuda(cudaMemcpy(&fault,&a.stats->fault,sizeof fault,cudaMemcpyDeviceToHost));
    if (fault&BAD_CERT) throw Failure{"certificate_nonfinite"};
    if (fault&CAPABILITY) throw Failure{"unsupported_model"};
    if (fault&BAD_TOL) throw Failure{"invalid_tolerance"};
    if (fault) throw Failure{"invalid_model"};
}

template<class Fn> void tiles(View a,size_t n,Fn launch)
{
    for (size_t begin=0;begin<n;begin+=a.width) {
        size_t count=std::min(n-begin,size_t(a.width));
        cuda(cudaMemset(a.scratch,0,size_t(DIGITS)*a.width*sizeof(Word)));
        launch(begin,count);
        cuda(cudaGetLastError());
    }
}

Receipt dispatch(Resources &storage,const char *file,double tolerance)
{
    View a{};
    a.p=storage.upload_model();
    storage.certificate(a,file);
    size_t n=a.p.Q.ncol,m=a.p.A.nrow;
    a.tolerance=tolerance;
    a.stats=storage.allocate<Stats>(1);
    cuda(cudaMemset(a.stats,0,sizeof(Stats)));
    inspect(a);
    a.width=int(std::min(size_t(TILE),std::max(m,n)));
    a.scratch=storage.allocate<Word>(size_t(a.width)*DIGITS);
    a.terms=storage.allocate<Word>(TERMS*DIGITS*LANES);
    a.sums=storage.allocate<Word>(OBJECTIVES*DIGITS);
    a.ax=storage.allocate<double>(m);
    cuda(cudaMemset(a.terms,0,TERMS*DIGITS*LANES*sizeof(Word)));
    auto *output=storage.allocate<Receipt>(1);
    tiles(a,n,[&](size_t start,size_t count) {
        objective_rows<<<blocks(count),THREADS>>>(a,start,count);
    });
    tiles(a,m,[&](size_t start,size_t count) {
        constraint_rows<<<blocks(count),THREADS>>>(a,start,count);
    });
    tiles(a,a.p.num_row_cones,[&](size_t start,size_t count) {
        cone_blocks<<<blocks(count),THREADS>>>(a,start,count);
    });
    tiles(a,a.p.qc.count,[&](size_t start,size_t count) {
        nonlinear_rows<<<blocks(count),THREADS>>>(a,start,count);
    });
    auto adjoint=[&](bool direct) {
        tiles(a,n,[&](size_t start,size_t count) {
            if (m) scatter<<<blocks(m),THREADS>>>(a,start,count,direct);
            if (direct) tangent_scatter<<<blocks(a.p.qc.count),THREADS>>>(a,start,count);
            adjoint_rows<<<blocks(count),THREADS>>>(a,start,count,direct);
        });
    };
    adjoint(false);
    if (a.p.qc.count) adjoint(true);
    combine<<<blocks(DIGITS),THREADS>>>(a);
    finish<<<1,1>>>(a,output);
    cuda(cudaGetLastError());
    Receipt result{};
    cuda(cudaMemcpy(&result,output,sizeof result,cudaMemcpyDeviceToHost));
    return result;
}

const char *boolean(bool v) { return v?"true":"false"; }
int emit(const Receipt &o,const Model &p)
{
    require(!o.fault,"arithmetic_range");
    std::printf("{\"backend\":\"cuda\",\"status\":\"%s\",\"checked\":true,"
                "\"pass\":%s,\"direct_pass\":%s,\"n\":%zu,\"m\":%zu,\"qc\":%zu,"
                "\"box_domain\":%s,\"bound_dual_domain\":%s,\"row_dual_domain\":%s,"
                "\"cone_dual_domain\":%s,\"multiplier_domain\":%s",
                o.pass?"verified":"rejected",boolean(o.pass),boolean(o.direct_pass),
                p.Q.ncol,p.A.nrow,p.qc.count,boolean(o.box_domain),boolean(o.bound_domain),
                boolean(o.row_domain),boolean(o.cone_domain),boolean(o.lambda_domain));
    std::printf(",\"reader\":\"raw_gpu\"");
    for (int i=0;i<FIELDS;++i) {
        std::printf(",\"%s\":",names[i]);
        if (o.present[i]) std::printf("%.17g",o.value[i]);
        else std::printf("null");
    }
    std::puts("}");
    return o.pass?0:1;
}
int invalid(const char *why) {
    std::printf("{\"backend\":\"cuda\",\"status\":\"invalid\",\"checked\":false,"
                "\"pass\":false,\"direct_pass\":false,\"reason\":\"%s\"}\n",why);
    return 2;
}
} // namespace replay

int main(int argc,char **argv)
try {
    using namespace replay;
    bool extended=argc>1 && !std::strcmp(argv[1],"--lp-extended");
    if (extended) { --argc; ++argv; }
    require(argc==3 || argc==4,"usage_replay_model_certificate_optional_tolerance");
    double tol=1e-6;
    if (argc==4) {
        char *end=nullptr;
        tol=std::strtod(argv[3],&end);
        require(end!=argv[3] && !*end,"invalid_tolerance");
    }
    Resources input;
    input.extended=extended;
    struct Cards {
        CCFile f{};
        ~Cards() { cc_file_release(&f); }
    } cards;
    require(!cc_file_read(argv[1],&cards.f),"raw_loader_rejected");
    gd::Problem loaded(cards.f);
    input.host=loaded.p;
    return emit(dispatch(input,argv[2],tol),input.host);
} catch (const replay::Failure &e) {
    return replay::invalid(e.why);
} catch (...) {
    return replay::invalid("replay_exception");
}
