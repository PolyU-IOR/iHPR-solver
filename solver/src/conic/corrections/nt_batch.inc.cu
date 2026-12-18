// The full cone metric and the arrow system share one NT implementation.
// Here all primal blocks have Lorentz domains and fixed head increments.
namespace conic::nt {
struct Batch::Data {
    Model p{};
    State pair{};
    Work w{};
    Change *parts;
    double *rhs;
};
Batch::Batch(Pool &pool,int groups,int n,int *bad):mem(std::make_unique<Data>()){
    auto &a=*mem;
    auto vec=[&](){return pool.alloc<double>(n);};
    a.p.n=a.p.N=n;a.p.ng=groups;
    a.p.g=pool.alloc<Group>(groups);
    a.pair={vec(),vec(),pool.alloc<double>(n,true)};
    a.w={{vec(),vec()},vec(),vec(),vec(),vec(),vec(),bad};
    a.rhs=vec();a.parts=pool.alloc<Change>(blocks(groups));
    s={a.p.g,a.pair.u,a.pair.v,vec(),a.w.dv,a.w.h.d,a.w.h.f,a.w.target,pool.alloc<Step>(1)};
}
Batch::~Batch()=default;
void Batch::right(bool correct){
    auto &a=*mem;int G=blocks(a.p.ng);
    if(correct)nt::right<true><<<G,B>>>(a.p,a.pair,a.w,s.step,s.du,a.rhs);
    else nt::right<false><<<G,B>>>(a.p,a.pair,a.w,s.step,s.du,a.rhs);
}
void Batch::limit(bool correct){
    auto &a=*mem;int G=blocks(a.p.ng);
    direction<<<G,B>>>(a.p,a.pair,a.w,s.du,a.parts);
    fraction<<<1,B>>>(a.parts,G,s.step,correct,a.w.bad);
}
}
