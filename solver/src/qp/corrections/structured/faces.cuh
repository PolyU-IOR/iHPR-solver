#pragma once
#include "product_grid.cuh"
namespace gd::reduced::elliptic {
// The same layer labeling as in the one-edge control reduction. Here the
// number of external neighbors distinguishes a side from a corner.
struct Edge {
    int b,u,k,slot;
    double gain,linear,observe,control,quadratic;
};
struct Lattice {
    Product a;
    int k;
    Edge *face;
    double *scale;
};
__global__ void degree_map(Model p,Product a,int *bad){
    int i=int(idx());if(i>=a.n||a.own[i]<0)return;
    int r=a.own[i],n=0;
    for(size_t t=p.A.row_ptr[r];t<p.A.row_ptr[r+1];++t)
        n+=a.own[p.A.col_ind[t]]<0;
    a.tag[i]=n;
    if(n==2)atomicMin(a.first,i);
    if(n>2)reject(bad);
}
__global__ void first_edge(Model p,Product a,int cap,int *bad){
    int c=*a.first,prev=-1;
    for(int k=1;k<=cap;++k){
        if(c<0||c>=a.n||a.own[c]<0||!a.tag[c]||a.pos[c]>=0)break;
        a.x[a.J-k]=c;a.pos[c]=a.J-k;
        if(k>1&&a.tag[c]==2){*a.first=k;return;}
        int next=-1,r=a.own[c];
        for(size_t t=p.A.row_ptr[r];t<p.A.row_ptr[r+1];++t){
            int j=int(p.A.col_ind[t]);
            if(j!=c&&j!=prev&&a.own[j]>=0&&a.tag[j])next=j;
        }
        prev=c;c=next;
    }
    reject(bad);
}
__global__ void grid_data(Model p,Lattice d,int *bad){
    auto a=d.a;
    int i=int(idx());if(i>=a.J)return;
    int n=a.N,j=i%n,l=i/n,v=a.x[i],r=a.own[v];
    double center=entry(p.A,a.id(0),a.x[0]),right=entry(p.A,a.id(0),a.x[1]),
           up=entry(p.A,a.id(0),a.x[n]),h=diag(p,a.x[0]);
    if(degree(p.A,r)!=5||entry(p.A,r,v)!=center||diag(p,v)!=h||h<0||
       !(right<0&&up<0&&center>=-2.*(right+up))||
       (j&&entry(p.A,r,a.x[i-1])!=right)||(j+1<n&&entry(p.A,r,a.x[i+1])!=right)||
       (l&&entry(p.A,r,a.x[i-n])!=up)||(l+1<a.L&&entry(p.A,r,a.x[i+n])!=up))
        return reject(bad);
    a.rhs[i]=p.AL[r];
    if(!i){d.scale[0]=center;d.scale[1]=right;d.scale[2]=up;d.scale[3]=h;}
}
__global__ void faces(Model p,Lattice d,int *bad){
    int i=int(idx());if(i>=d.k)return;
    auto a=d.a;
    auto D=p.qc.diagonal,A=p.qc.linear;
    if(degree(D,i)!=1||degree(A,i)!=3)return reject(bad);
    int h=int(D.row_ptr[i]),b=int(D.col_ind[h]),u=-1,k=-1;
    double gain=0.,ob=0.,lin=0.,ctl=0.;
    if(a.own[b]>=0||degree(p.AT,b)!=4)return reject(bad);
    for(size_t t=A.row_ptr[i];t<A.row_ptr[i+1];++t){
        int j=int(A.col_ind[t]);
        if(j==b)lin=A.values[t];
        else if(a.own[j]<0){u=j;ctl=A.values[t];}
        else{k=a.pos[j];ob=A.values[t];}
    }
    if(u<0||k<0||degree(p.AT,u)!=2||!lin||!ob||!ctl||
       atomicCAS(a.pos+b,-1,i)!=-1||atomicCAS(a.pos+u,-1,i)!=-1)return reject(bad);
    gain=-entry(p.A,a.id(k),b);
    int x=k%a.N,y=k/a.N,slot=y==0?x:y+1==a.L?a.N+x:x==0?2*a.N+y:
                                x+1==a.N?2*a.N+a.L+y:-1;
    if(slot<0||!gain||!(D.values[h]>0.))return reject(bad);
    d.face[i]={b,u,k,slot,gain,lin,ob,ctl,D.values[h]};
}
bool recognize(Work& w,Model p,Lattice& d){
    auto& a=d.a;
    a.J=a.m=int(p.A.nrow-p.qc.cone_dim);a.n=int(p.Q.ncol);d.k=int(p.qc.count);
    if(!d.k||d.k>8192||a.J<9||d.k%2||a.n!=a.J+2*d.k||p.qc.diagonal.nnz!=size_t(d.k)||
       p.qc.linear.nnz!=size_t(3*d.k)||p.Q.nnz>size_t(a.n))return false;
    auto ints=[&](int n){return w.mem.alloc<int>(n);};
    a.own=ints(a.n);a.pos=ints(a.n);a.x=ints(a.J);a.tag=ints(a.n);a.first=ints(1);
    a.rhs=w.vec(a.J);d.scale=w.vec(4);d.face=w.mem.alloc<Edge>(d.k);
    cuda_ok(cudaMemsetAsync(a.first,0x7f,sizeof(int)));
    for(auto g:{a.own,a.pos})cuda_ok(cudaMemsetAsync(g,-1,a.n*sizeof(int)));
    centers<<<blocks(a.n),256>>>(p,a,w.bad);w.ops.kernel_launches++;
    if(read_control(w.bad))return false;
    degree_map<<<blocks(a.n),256>>>(p,a,w.bad);
    first_edge<<<1,1>>>(p,a,std::min(a.J,d.k/2),w.bad);w.ops.kernel_launches+=2;
    if(read_control(w.bad))return false;
    a.N=read_control(a.first);a.L=d.k/2-a.N;
    if(a.N<3||a.L<3||a.N*a.L!=a.J)return false;
    layer<<<1,512>>>(p,a,w.bad);w.ops.kernel_launches++;
    if(read_control(w.bad))return false;
    grid_data<<<blocks(a.J),256>>>(p,d,w.bad);
    faces<<<blocks(d.k),256>>>(p,d,w.bad);
    w.ops.kernel_launches+=2;
    return !read_control(w.bad);
}
}
