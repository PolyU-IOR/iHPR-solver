#pragma once
#include "horizon.cuh"

namespace gd::reduced {
struct Mesh {
    Grid g;
    int K,P,F,R;
    int *tag,*first;
    Pair *rows;
    double2 *cross;
    Row *sides;
    __device__ int pos(int t,int i,int j)const{return t*F+i*R+j;}
    __device__ int trace(int k)const{return pos(k/K,g.S-1,k%K+1);}
    __device__ bool inside(int i,int j)const{return i>0&&i<g.S-1&&j>0&&j<=K;}
};
__global__ void dimensions(Model p,int *ct,int *bad){
    int i=int(idx());if(i>=int(p.Q.ncol))return;
    if(degree(p.Q,i)&&(degree(p.Q,i)>1||p.Q.col_ind[p.Q.row_ptr[i]]!=size_t(i)))reject(bad);
    if(p.l[i]!=p.u[i]&&degree(p.AT,i)==1)atomicAdd(ct,1);
    if(i<int(p.A.nrow)){
        int d=degree(p.A,i);
        if(d==5||d==10)atomicAdd(ct+1,1);
        else if(d!=3&&d!=4)reject(bad);
        if(p.AL[i]!=0||p.AU[i]!=0)reject(bad);
    }
}
// Mark the interior nodes adjacent to the controlled edge at the final time.
__global__ void mark(Model p,Mesh a,int *bad){
    auto g=a.g;
    int i=int(idx());if(i>=g.n||!g.input(p,i))return;
    int r=int(p.AT.col_ind[p.AT.row_ptr[i]]);
    if(degree(p.A,r)!=4){reject(bad);return;}
    for(size_t k=p.A.row_ptr[r];k<p.A.row_ptr[r+1];++k){
        int j=int(p.A.col_ind[k]);
        if(p.A.values[k]<0&&g.time[j]==g.T-1&&atomicCAS(a.tag+j,-1,r)!=-1)reject(bad);
    }
}
__global__ void endpoint(Model p,Mesh a,int *bad){
    int i=int(idx());if(i>=a.g.n||a.tag[i]<0)return;
    int r=a.g.own[i],d=0;
    for(size_t k=p.A.row_ptr[r];k<p.A.row_ptr[r+1];++k){
        int j=int(p.A.col_ind[k]);
        d+=j!=i&&a.tag[j]>=0;
    }
    if(d==1)atomicMin(a.first,i);
    else if(d!=2)reject(bad);
}
__global__ void rectangle(Model p,Mesh a,int *bad){
    auto g=a.g;
    int j=threadIdx.x+1;
    const int top=g.T-1;
    if(j==1){
        int i=*a.first,prev=-1;
        for(int k=1;k<=a.K;k++){
            if(i<0||i>=g.n||g.own[i]<0){reject(bad);break;}
            int next=-1,r=g.own[i];
            g.assign(a.pos(top,g.S-2,k),i,r,bad);
            for(size_t l=p.A.row_ptr[r];l<p.A.row_ptr[r+1];++l){
                int c=int(p.A.col_ind[l]);
                if(c!=prev&&c!=i&&a.tag[c]>=0)next=c;
            }
            prev=i;i=next;
        }
    }
    __syncthreads();
    for(int k=g.S-3;k>0;--k){
        int r=g.row[a.pos(top,k+1,j)],i=-1;
        if(r>=0)for(size_t l=p.A.row_ptr[r];l<p.A.row_ptr[r+1];++l){
            int c=int(p.A.col_ind[l]);
            if(g.time[c]==top&&g.pos[c]<0){
                if(i>=0)reject(bad);
                i=c;
            }
        }
        __syncthreads();
        if(i<0)reject(bad);
        else g.assign(a.pos(top,k,j),i,g.own[i],bad);
        __syncthreads();
    }
}
__global__ void depth(Mesh a,int *bad){
    auto g=a.g;
    int k=int(idx());if(k>=a.F||!a.inside(k/a.R,k%a.R))return;
    int i=g.x[g.m-a.F+k];
    for(int t=g.T-2;t>=0;--t){
        if(i<0||(i=g.prev[i])<0||g.time[i]!=t){reject(bad);return;}
        g.assign(t*a.F+k,i,g.own[i],bad);
    }
}
__global__ void rim(Model p,Mesh a,int *bad){
    auto g=a.g;
    int r=int(idx());if(r>=int(p.A.nrow)||g.used[r]>=0)return;
    int near=-1,far=-1,edge=-1,u=-1;
    for(size_t w=p.A.row_ptr[r];w<p.A.row_ptr[r+1];++w){
        int c=int(p.A.col_ind[w]);
        if(g.time[c]>=0){
            if(p.A.values[w]<0)near=g.pos[c];
            else far=g.pos[c];
        }else if(g.input(p,c))u=c;
        else edge=c;
    }
    if(near<0||far<0||edge<0||near/a.F!=far/a.F){reject(bad);return;}
    int d=near-far,t=near/a.F,i=(near%a.F)/a.R,j=near%a.R;
    if(!((i==1&&d==-a.R)||(i==g.S-2&&d==a.R)||(j==1&&d==-1)||(j==a.K&&d==1))||
       (u>=0)!=(d==a.R)){reject(bad);return;}
    g.assign(near+d,edge,r,bad);
    if(u>=0){
        int l=t*a.K+j-1;
        if(l<0||l>=a.P||atomicCAS(g.u+l,-1,u)!=-1){reject(bad);return;}
        g.h[l]=-entry(p.A,r,u);
    }
}
__global__ void complete(Model p,Mesh a,int *bad){
    auto g=a.g;
    int i=int(idx());
    if(i<int(p.A.nrow)&&g.used[i]<0)reject(bad);
    if(i<a.P&&g.u[i]<0)reject(bad);
    if(i<g.n){
        int k=g.pos[i];
        if(k>=0){
            if(p.l[i]>=p.u[i]||g.input(p,i)||(k<g.m-a.F&&(diag(p,i)||p.c[i])))reject(bad);
        }else if(!g.input(p,i)&&degree(p.AT,i)&&(p.l[i]!=0||p.u[i]!=0))reject(bad);
    }
    if(i>=g.m)return;
    bool corner=(i%a.R==0||i%a.R==a.R-1)&&((i%a.F)/a.R==0||(i%a.F)/a.R==g.S-1);
    if((g.row[i]<0)!=corner||(g.x[i]<0)!=corner)reject(bad);
}
__global__ void templates(Model p,Mesh a){
    auto g=a.g;
    int i=int(idx());if(i>=g.S)return;
    int R=a.R,k=a.pos(g.T-1,i,1),N=g.S-1;
    auto c=[&](int row,int col){return entry(p.A,g.row[row],g.x[col]);};
    if(i<2){
        int j=a.pos(g.T-1,1,i?R-1:0),d=i?-1:1;
        a.sides[i]={c(j,j+d),c(j,j),c(j,j+2*d)};
    }
    Pair h{};
    h.a={c(k,!i?k+2*R:k-R),c(k,k),c(k,i==N?k-2*R:k+R)};
    if(i&&i<N){
        int j=k-a.F;
        h.b={c(k,j-R),c(k,j),c(k,j+R)};
        a.cross[i]={c(k,k+1),c(k,j+1)};
    }
    a.rows[i]=h;
}
__global__ void validate_mesh(Model p,Mesh a,int *bad){
    auto g=a.g;
    int k=int(idx());if(k>=g.m||g.row[k]<0)return;
    int t=k/a.F,i=(k%a.F)/a.R,j=k%a.R,r=g.row[k];
    int N=g.S-1,R=a.R;
    auto q=a.rows[i];
    int count=0;
    for(size_t w=p.A.row_ptr[r];w<p.A.row_ptr[r+1];++w){
        int c=int(p.A.col_ind[w]),l=g.pos[c];
        double v=0.;
        if(l<0){
            if(i==N&&c==g.u[t*a.K+j-1])v=-g.h[t*a.K+j-1];
            else if(p.l[c]==0&&p.u[c]==0)continue;
        }else if(!j||j==R-1){
            auto d=a.sides[j!=0];int h=j?-1:1;
            v=l==k?d.d:l==k+h?d.l:l==k+2*h?d.r:0.;
        }else if(!i||i==N){
            v=l==k?q.a.d:l==(!i?k+2*R:k-R)?q.a.l:l==(i==N?k-2*R:k+R)?q.a.r:0.;
        }else{
            int prev=t-l/a.F,d=l%a.F-k%a.F;
            if(prev==0||prev==1){
                auto b=prev?q.b:q.a;auto cross=a.cross[i];
                v=d==0?b.d:d==R?b.r:d==-R?b.l:abs(d)==1?(prev?cross.y:cross.x):0.;
            }
        }
        if(!v||v!=p.A.values[w])reject(bad);
        ++count;
    }
    if(count!=(a.inside(i,j)?(t?10:5):3+(i==N)))reject(bad);
}
inline bool extract_surface(Work &w,Model p,Mesh& a){
    int n=int(p.Q.ncol),m=int(p.A.nrow);
    auto counts=w.mem.alloc<int>(2,true);
    dimensions<<<blocks(n),256>>>(p,counts,w.bad);w.ops.kernel_launches++;
    if(read_control(w.bad))return false;
    int P=read_control(counts),bulk=read_control(counts+1);
    if(!P||bulk%P||bulk/P<4||bulk/P>256)return false;
    int S=bulk/P+2,edges=m-bulk-2*P;
    if(edges<=0||edges%(2*(S-2)))return false;
    int T=edges/(2*(S-2)),K=P/T,R=K+2,F=S*R;
    if(T<2||T>512||P%T||K<4||K>256||P>65536)return false;
    auto slot=[&](int size,int b=-1){
        auto v=w.mem.alloc<int>(size);
        cuda_ok(cudaMemsetAsync(v,b,size*sizeof(int)));return v;
    };
    Grid g{S,T,n,T*F,slot(n),slot(n),slot(n),slot(n),slot(n),slot(T*F),slot(T*F),
           slot(P),slot(m),w.vec(P),nullptr};
    a={g,K,P,F,R,slot(n),slot(1,0x7f),w.mem.alloc<Pair>(S),w.mem.alloc<double2>(S,true),w.mem.alloc<Row>(2)};
    predecessor<<<blocks(m),256>>>(p,g,w.bad,10);
    layers<<<blocks(n),256>>>(p,g,w.bad);
    initial<<<blocks(n),256>>>(p,g,w.bad,5);
    mark<<<blocks(n),256>>>(p,a,w.bad);
    w.ops.kernel_launches+=4;
    if(read_control(w.bad))return false;
    endpoint<<<blocks(n),256>>>(p,a,w.bad);
    rectangle<<<1,K>>>(p,a,w.bad);
    depth<<<blocks(F),256>>>(a,w.bad);
    rim<<<blocks(m),256>>>(p,a,w.bad);
    complete<<<blocks(std::max(g.m,n)),256>>>(p,a,w.bad);
    w.ops.kernel_launches+=5;
    if(read_control(w.bad))return false;
    templates<<<blocks(S),256>>>(p,a);
    validate_mesh<<<blocks(g.m),256>>>(p,a,w.bad);
    w.ops.kernel_launches+=2;
    return !read_control(w.bad);
}
}
