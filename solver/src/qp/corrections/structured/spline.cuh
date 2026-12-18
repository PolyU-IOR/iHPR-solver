#pragma once
namespace gd::reduced::flow::spline {
// Path topology only. The coefficients, measurements and solve stay on the GPU.
struct Node {int x=-1,r=-1,s=-1,b=-1;};
bool chain(Mat A,size_t qnnz,std::vector<Node> &o){
    int n=int(o.size());
    auto row=host(A.row_ptr,A.nrow+1),col=host(A.col_ind,A.nnz);
    std::vector<std::vector<int>> adj(n);
    if(A.nrow+2==size_t(n)&&qnnz==size_t(n)){
        // Consecutive triples determine a path up to reversal for n >= 5.
        if(n<5)return false;
        for(int r=0;r<n-2;++r){
            if(row[r+1]-row[r]!=3)return false;
            for(size_t t=row[r];t<row[r+1];++t)
                if(adj[col[t]].size()>=3)return false;
                else adj[col[t]].push_back(r);
        }
        int a=0;
        while(a<n&&adj[a].size()!=1)++a;
        if(a==n)return false;
        int b=-1,r=adj[a][0];
        for(size_t t=row[r];t<row[r+1];++t)if(adj[col[t]].size()==2)b=int(col[t]);
        if(b<0)return false;
        std::vector<bool> used(n,false);
        used[a]=used[b]=true;o[0].x=a;o[1].x=b;
        for(int i=1;i<n-1;++i){
            int next=-1;
            for(int j:adj[a])if(j!=o[i-1].b){
                bool has=false;int h=-1;
                for(size_t t=row[j];t<row[j+1];++t){
                    int q=int(col[t]);has|=q==b;
                    if(!used[q])h=q;
                }
                if(has&&h>=0){
                    if(next>=0)return false;
                    next=h;o[i].b=j;
                }
            }
            if(next<0)return false;
            used[next]=true;o[i+1].x=next;a=b;b=next;
        }
        return true;
    }
    // Every ordinate belongs to a slope and a curvature row. Only a
    // private auxiliary variable can occur just once on a bounded path.
    std::vector<int> degree(n);
    for(auto j:col)++degree[j];
    if(std::find(degree.begin(),degree.end(),0)!=degree.end())return false;
    int count=n-int(std::count(degree.begin(),degree.end(),1));
    if(count<3||qnnz>size_t(count)||qnnz+2<size_t(count))return false;
    size_t keep=0;
    for(int r=0;r<int(A.nrow);++r){
        size_t begin=row[r],end=row[r+1];
        if(end-begin>3)return false;
        row[r]=keep;
        for(size_t t=begin;t<end;++t)if(degree[col[t]]>1)col[keep++]=col[t];
    }
    row[A.nrow]=keep;
    for(int r=0;r<int(A.nrow);++r){
        size_t t=row[r],len=row[r+1]-t;
        if(len==3)continue;
        if(len!=2)return false;
        int i=int(col[t]),j=int(col[t+1]);
        if(i==j)return false;
        for(int x:{i,j}){
            auto &a=adj[x];
            if(std::find(a.begin(),a.end(),i+j-x)==a.end())a.push_back(i+j-x);
            if(a.size()>2)return false;
        }
    }
    int x=-1,prev=-1;
    for(int i=0;i<n;++i)if(adj[i].size()==1){x=i;break;}
    std::vector<int> pos(n,-1);
    o.resize(count);n=count;
    for(int i=0;i<n;++i){
        if(x<0||pos[x]>=0)return false;
        o[i].x=x;pos[x]=i;
        int next=-1;
        for(int y:adj[x])if(y!=prev)next=y;
        prev=x;x=next;
    }
    for(int r=0;r<int(A.nrow);++r){
        int lo=n,hi=-1,len=int(row[r+1]-row[r]);
        for(size_t t=row[r];t<row[r+1];++t){
            int i=pos[col[t]];lo=std::min(lo,i);hi=std::max(hi,i);
        }
        if(hi-lo+1!=len)return false;
        int &id=len==3?o[lo+1].b:(o[lo].r<0?o[lo].r:o[lo].s);
        if(id>=0)return false;
        id=r;
    }
    for(int i=0;i<n-1;++i)if(o[i].r<0||(i&&o[i].b<0))return false;
    return true;
}
constexpr int cap=128;
struct Curve {int l,u,k,id[cap];double mass[cap];};
struct Sample {double t,a,w,c,x,g,lo,hi,sign;int left,right;};
__device__ double value(Mat a,int r,int j){
    for(auto t=a.row_ptr[r];t<a.row_ptr[r+1];++t)
        if(a.col_ind[t]==size_t(j))return a.values[t];
    return 0.;
}
__device__ int auxiliary(Mat a,int r,int j,int k){
    for(auto t=a.row_ptr[r];t<a.row_ptr[r+1];++t){
        int u=int(a.col_ind[t]);
        if(u!=j&&u!=k)return u;
    }
    return -1;
}
__global__ void inspect(Model p,int n,Node *o,Sample *v,int *bad){
    int i=int(idx());if(i>=n)return;
    Node a=o[i];auto &s=v[i];auto A=p.A;
    int j=a.x,b=o[1].b;
    double f=s.sign=copysign(1.,value(A,b,o[0].x))*(p.AL[b]==0.?1.:-1.);
    size_t r=p.Q.row_ptr[j],len=p.Q.row_ptr[j+1]-r;
    s.w=len?p.Q.values[r]:0.;s.c=f*p.c[j];
    if(p.l[j]!=-INFINITY||p.u[j]!=INFINITY||
       (len?(len!=1||p.Q.col_ind[r]!=size_t(j)||!(s.w>0.)):((i&&i+1<n)||s.c!=0.)))return reject(bad);
    if(i+1==n)return;
    if(a.r<0){
        s.lo=-INFINITY;s.hi=INFINITY;s.a=1.;
        if(!i)return;
        double l=value(A,a.b,o[i-1].x),u=value(A,a.b,o[i+1].x);
        s.a=u/l; // adjacent inverse interval length ratio
        if(!(s.a>0.&&isfinite(s.a))||fabs(l+value(A,a.b,j)+u)>1.e-13*fmax(fabs(l),fabs(u))||
           !(f*l>0.?(p.AL[a.b]==0.&&p.AU[a.b]==INFINITY):
                     (p.AU[a.b]==0.&&p.AL[a.b]==-INFINITY)))reject(bad);
        return;
    }
    s.a=fabs(value(A,a.r,o[i+1].x));s.lo=-INFINITY;s.hi=INFINITY;
    for(int h:{a.r,a.s})if(h>=0){
        double t=value(A,h,o[i+1].x);
        if(!t||fabs(t)!=s.a||value(A,h,j)!=-t)return reject(bad);
        double L=p.AL[h],U=p.AU[h];
        int z=auxiliary(A,h,j,o[i+1].x);
        if(z>=0){
            // L = t (x[k]-x[j]) + b s. Project out only a zero-cost
            // singleton. The resulting interval is exact for either sign.
            double b=value(A,h,z);
            if(!b||L!=U||!isfinite(L)||p.c[z]!=0.||
               p.Q.row_ptr[z]!=p.Q.row_ptr[z+1])return reject(bad);
            L=fma(-b,b>0.?p.u[z]:p.l[z],L);
            U=fma(-b,b>0.?p.l[z]:p.u[z],U);
        }
        double lo=f*t>0.?L:-U,hi=f*t>0.?U:-L;
        if(lo>s.lo){s.lo=lo;s.left=h;}
        if(hi<s.hi){s.hi=hi;s.right=h;}
    }
    if(!(s.lo<s.hi&&isfinite(s.hi-s.lo)))return reject(bad);
    if(i){
        double l=value(A,a.b,o[i-1].x),u=value(A,a.b,o[i+1].x);
        double t=fabs(value(A,o[i-1].r,j)),scale=fmax(fabs(l),fabs(u));
        if(!l||!u||fabs(l/t-u/s.a)>1.e-13*fabs(l/t)||
           fabs(l+value(A,a.b,j)+u)>1.e-13*scale||
           !(f*l>0.?(p.AL[a.b]==0.&&p.AU[a.b]==INFINITY):
                     (p.AU[a.b]==0.&&p.AL[a.b]==-INFINITY)))reject(bad);
    }
}
// The initial one-knot curve has the endpoint trend of the HPR iterate,
// rounded to the closest feasible breakpoint.
__global__ void start(int n,Node *o,Sample *v,Curve *c,Point warm,int *bad){
    if(*bad)return;
    int l=c->l=int(!v[0].w),u=c->u=n-1-int(!v[n-1].w);
    bool open=o[0].r<0;
    if(u-l<2||(open&&(l||u!=n-1)))return reject(bad);
    double lo=v[0].lo,hi=v[0].hi;
    v[0].t=0.;
    for(int i=0;i<n-1;++i){
        if(v[i].lo!=lo||v[i].hi!=hi)return reject(bad);
        if(open&&i)v[i].a*=v[i-1].a;
        v[i+1].t=v[i].t+1./v[i].a;
        if(!(v[i+1].t>v[i].t&&isfinite(v[i+1].t)))return reject(bad);
    }
    if(open){
        // A zero-mass warm knot preserves feasibility even for a poor guess.
        double slope=0.,largest=0.;int h=-1;
        for(int i=0;i<u;++i){
            double s=v[0].sign*(warm.x[o[i+1].x]-warm.x[o[i].x])*v[i].a;
            if(i&&s-slope>largest){largest=s-slope;h=i;}
            slope=s;
        }
        c->k=1;c->id[0]=0;c->mass[0]=0.;
        if(h>0){c->id[1]=h;c->mass[1]=0.;++c->k;}
        c->id[c->k]=u;c->mass[c->k++]=0.;return;
    }
    double dx=v[0].sign*(warm.x[o[u].x]-warm.x[o[l].x]);
    double target=(hi*v[u].t-lo*v[l].t-dx)/(hi-lo);
    int h=l;
    while(h<u&&v[h].t+v[h+1].t<2.*target)++h;
    c->k=1;c->id[0]=h;c->mass[0]=hi-lo;
}
// On a fixed support, hat functions overlap only at neighboring knots.
// A restricted minimizer therefore requires just one tridiagonal solve.
__global__ void step(Sample *v,Curve *c,double tol,int *state){
    __shared__ double d[cap],e[cap],y[cap],jump[cap];
    int j=threadIdx.x,k=c->k,l=c->l,u=c->u;
    int *p=c->id;
    const double lo=v[0].lo,hi=v[0].hi;
    if(j<k){
        int a=j?p[j-1]+1:l,b=j+1<k?p[j+1]-1:u;
        double t=v[p[j]].t,h=0.,g=0.,off=0.;
        for(int i=a;i<=b;++i){
            double s=v[i].t-t,r=0.,z=1.;
            if(s<0.){if(j)z+=s/(t-v[p[j-1]].t);else r=lo*s;}
            if(s>0.){if(j+1<k)z-=s/(v[p[j+1]].t-t);else r=hi*s;}
            double w=z*v[i].w;
            h+=w*z;g-=w*r+z*v[i].c;
            if(s>0.)off+=w*(1.-z);
        }
        d[j]=h;e[j]=off;y[j]=g;
    }
    __syncthreads();
    if(j)return;
    for(int i=0;i<k;++i){
        if(i){double q=e[i-1]/d[i-1];d[i]-=q*e[i-1];y[i]-=q*y[i-1];}
        if(!(d[i]>0.)){*state=-1;return;}
    }
    for(int i=k-1;i>=0;--i)y[i]=(y[i]-(i+1<k?e[i]*y[i+1]:0.))/d[i];
    bool open=!isfinite(lo);
    double slope=lo,alpha=1.;int drop=-1;
    for(int i=0;i<k;++i){
        double next=i+1<k?(y[i+1]-y[i])/(v[p[i+1]].t-v[p[i]].t):hi;
        jump[i]=open&&(!i||i==k-1)?0.:next-slope;slope=next;
        if(!isfinite(jump[i])){*state=-1;return;}
        if(jump[i]<0.){
            double f=c->mass[i]/(c->mass[i]-jump[i]);
            if(f<=alpha){alpha=f;drop=i;}
        }
    }
    if(drop>=0){
        for(int i=0;i<k;++i)if(i!=drop){
            int a=i-(i>drop);p[a]=p[i];
            c->mass[a]=fmax(0.,(1.-alpha)*c->mass[i]+alpha*jump[i]);
        }
        --c->k;return;
    }
    // A backward pass computes every hinge price by summing residuals twice.
    double sum=0.,g=0.,best=0.;int add=u,h=k-1;
    if(open){
        // Solve D' price = residual between adjacent knots with zero
        // Dirichlet prices. Two local sums avoid global cancellation.
        for(int t=0;t+1<k;++t){
            int a=p[t],b=p[t+1];double L=v[b].t-v[a].t;
            v[a].x=y[t];v[a].g=0.;sum=0.;
            for(int i=a+1;i<b;++i){
                double z=v[i].t-v[a].t;
                v[i].x=fma(z/L,y[t+1]-y[t],y[t]);
                sum=fma(z,fma(v[i].w,v[i].x,v[i].c),sum);
                v[i].g=-(v[b].t-v[i].t)*sum/L;
            }
            sum=0.;
            for(int i=b-1;i>a;--i){
                v[i].g-=(v[i].t-v[a].t)*sum/L;
                if(v[i].g<best){best=v[i].g;add=i;}
                sum=fma(v[b].t-v[i].t,fma(v[i].w,v[i].x,v[i].c),sum);
            }
        }
        v[u].x=y[k-1];v[u].g=0.;
    }else for(int i=u;i>=l;--i){
        while(h&&i<p[h])--h;
        if(i<u)g+=(v[i+1].t-v[i].t)*sum;
        v[i].g=g;
        if(g<best){best=g;add=i;}
        double a=i<p[0]?lo:h+1==k?hi:(y[h+1]-y[h])/(v[p[h+1]].t-v[p[h]].t);
        v[i].x=fma(a,v[i].t-v[p[h]].t,y[h]);
        sum+=fma(v[i].w,v[i].x,v[i].c);
    }
    double gap=0.;int at=0;
    for(int i=0;i<k;++i){
        c->mass[i]=jump[i];gap+=jump[i]*(v[p[i]].g-best);
        if(p[i]<add)++at;
    }
    if(open?best>=-.01*tol:(gap<=.01*tol||(at<k&&p[at]==add))){
        if(!open)v[u].g=best;
        *state=1;return;
    }
    if(k==cap){*state=-1;return;}
    for(int i=k;i>at;--i){p[i]=p[i-1];c->mass[i]=c->mass[i-1];}
    p[at]=add;c->mass[at]=0.;++c->k;
}
__global__ void recover(Model p,int n,Node *o,Sample *v,Curve *c,Point out){
    int i=int(idx()),l=c->l,u=c->u;
    if(i>=n)return;
    double f=v[0].sign,best=v[u].g;int j=o[i].x;
    if(i<l||i>u){
        int a=i<l?l:u,b=i<l?l+1:u-1;
        out.x[j]=f*(v[a].x+(v[i].t-v[a].t)*(v[b].x-v[a].x)/(v[b].t-v[a].t));
    }else out.x[j]=f*v[i].x;
    out.z[j]=0.;
    if(o[0].r>=0&&(i==l||i==u-1)){
        int r=i==l?v[i].left:v[i].right;
        out.y[r]=(i==l?v[l].g-best:best)*f*v[i].a/value(p.A,r,o[i+1].x);
    }
    if(i>l&&i<u){
        int r=o[i].b;
        double price=o[0].r<0?fmax(0.,v[i].g):v[i].g-best;
        out.y[r]=price*f*v[i].a/value(p.A,r,o[i+1].x);
    }
}
// A second kernel sees both recovered endpoints and the final row price.
__global__ void restore(Model p,int n,Node *o,Point out){
    int i=int(idx());if(i+1>=n)return;
    int j=o[i].x,k=o[i+1].x;
    for(int r:{o[i].r,o[i].s})if(r>=0){
        int z=auxiliary(p.A,r,j,k);if(z<0)continue;
        double b=value(p.A,r,z);
        double s=fma(-value(p.A,r,k),out.x[k]-out.x[j],p.AL[r])/b;
        out.x[z]=project(s,p.l[z],p.u[z]);
        out.z[z]=-b*out.y[r];
    }
}
bool fit(Work &w,Model p,Point warm,Point out,double tol,std::function<bool()> &accept){
    int n=int(p.Q.ncol);
    std::vector<Node> path(n);
    if(!chain(p.A,p.Q.nnz,path))return false;
    n=int(path.size());
    auto o=w.mem.upload(path.data(),n);
    auto v=w.mem.alloc<Sample>(n);auto c=w.mem.alloc<Curve>(1);
    inspect<<<blocks(n),256>>>(p,n,o,v,w.bad);
    start<<<1,1>>>(n,o,v,c,warm,w.bad);
    w.ops.kernel_launches+=2;
    if(read_control(w.bad))return false;
    for(int i=0;i<2*cap&&w.live();++i){
        ihpr_time::Span iteration_time(ihpr_time::Newton);
        step<<<1,cap>>>(v,c,tol,w.bad);
        ++w.ops.kernel_launches;++w.ops.steps;++w.ops.trials;
        ++w.ops.corrections;++w.ops.solves;++w.ops.factors;
        if(auto c=ihpr_console::active)c->correction(w.ops.steps,w.ops.corrections);
        int code=read_control(w.bad);
        if(code<0)return false;
        if(!code)continue;
        cuda_ok(cudaMemsetAsync(out.y,0,p.A.nrow*sizeof(double)));
        recover<<<blocks(n),256>>>(p,n,o,v,c,out);
        if(size_t(n)<p.Q.ncol){
            restore<<<blocks(n),256>>>(p,n,o,out);
            ++w.ops.kernel_launches;
        }
        ++w.ops.kernel_launches;
        if(accept()){w.ops.corrected=1;return true;}
        return false;
    }
    return false;
}
}
