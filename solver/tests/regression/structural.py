"""Small permutation- and sign-invariance tests with known optima, no external data.

Run 'python tests/regression/structural.py <empty-output-folder>' to write ten MPS files.
For each family the second problem changes a single structural condition
without changing the optimal value. None is part of the performance roster.
"""
import json
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

class Problem:
    def __init__(self,x):
        self.x=x
        self.n=len(x)
        self.bounds=[None]*self.n
        self.c=[0.]*self.n
        self.rows=[]
        self.q={}
        self.qc={}
        self.rng=Random(17091)

    def row(self,a,y=0.,kind="E",slack=0.):
        """Add one row with a prescribed primal slack and KKT price."""
        a=dict(a)
        assert not slack*y and (kind=="E" or (y>=0 if kind=="G" else y<=0))
        scale=self.rng.choice([-2,-1,.5,1])
        b=sum(v*self.x[j] for j,v in a.items())+slack
        for j,v in a.items():self.c[j]+=y*v
        if scale<0:kind=dict(L="G",G="L",E="E")[kind]
        self.rows.append((kind,{j:v*scale for j,v in a.items()},scale*b))

    def pair(self,i,j,v):
        if not v:return
        assert i<=j and (i,j) not in self.q
        self.q[i,j]=v
        self.c[i]-=v*self.x[j]
        if i!=j:self.c[j]-=v*self.x[i]

    def render(self):
        order=list(range(self.n))
        self.rng.shuffle(order)
        ix={j:i for i,j in enumerate(order)}
        r=list(range(len(self.rows)))
        self.rng.shuffle(r)
        cols=[[] for _ in order]
        out=["NAME VERIFY","ROWS"," N OBJ"]
        for i,k in enumerate(r):
            kind,a,b=self.rows[k]
            out.append(f" {kind} R{i}")
            for j,v in a.items():
                if v:cols[j].append((i,v))
        out.append("COLUMNS")
        for i,j in enumerate(order):
            out.append(f" X{i} OBJ {self.c[j]:.17g}")
            out.extend(f" X{i} R{k} {v:.17g}" for k,v in cols[j])
        out.append("RHS")
        out.extend(f" B R{i} {self.rows[k][2]:.17g}" for i,k in enumerate(r))
        out.append("BOUNDS")
        for i,j in enumerate(order):
            b=self.bounds[j]
            if b is None:out.append(f" FR U X{i}")
            elif b[0]==b[1]:out.append(f" FX U X{i} {b[0]:.17g}")
            else:
                assert b[0]<=self.x[j]<=b[1]
                out.extend([f" LO U X{i} {b[0]:.17g}",f" UP U X{i} {b[1]:.17g}"])
        if self.q:
            out.append("QUADOBJ")
            terms=sorted((*sorted((ix[i],ix[j])),v) for (i,j),v in self.q.items())
            out.extend(f" X{i} X{j} {v:.17g}" for i,j,v in terms)
        for k,terms in self.qc.items():
            out.append(f"QCMATRIX R{r.index(k)}")
            out.extend(f" X{ix[j]} X{ix[j]} {v:.17g}" for j,v in terms.items())
        out.append("ENDATA")
        value=sum(u*v for u,v in zip(self.c,self.x))
        value+=sum((.5 if i==j else 1)*v*self.x[i]*self.x[j] for (i,j),v in self.q.items())
        return ("\n".join(out)+"\n").encode(),value

def spline(decoy):
    # Nonuniform spacing, independent positive weights and two slope changes.
    n=389
    d=[(1,2,4)[i%3] for i in range(n-1)]
    x=[1.]
    for i,h in enumerate(d):x.append(x[-1]+h*((i>=87)+(i>=262)-1)/256)
    p=Problem(x)
    for i in range(n):p.pair(i,i,1+i%5)
    for i in range(1,n-1):
        a,b=1/d[i-1],1/d[i]
        p.row({i-1:a,i:-a-b,i+1:b},0 if i in (87,262,151) else i%7+1,
              "G",-.5 if decoy and i==151 else -1/256 if i in (87,262) else 0.)
    return p

def sign(i,j):
    return 1-2*(bin(i&j).count("1")%2)

def box(decoy):
    n=768
    p=Problem([(j%9-4)/4 for j in range(n)])
    for j in range(n):
        p.pair(j,j,1+j%11)
        p.bounds[j]=(-1,1)
        if abs(p.x[j])==1:p.c[j]-=p.x[j]*.5
    for i in range(13):
        a={j:sign(i,j) for j in range(n)}
        if i:p.row(a,(i%7-3)/4)
        else:
            p.row(a,0.,"G")
            # Force an exact opposite despite the independent row units.
            kind,coeff,rhs=p.rows[-1]
            p.rows.append(("G" if kind=="L" else "L",{j:v for j,v in coeff.items()},
                           rhs+((.5 if kind=="G" else -.5) if decoy else 0.)))
    return p

def tensor(decoy):
    a,b=9,7
    p=Problem([1+(i%5-2)/4 for i in range(a*b)])
    p.x[8]=0.  # A single PSD diagonal perturbation preserves this optimum.
    p.bounds=[(0,2)]*p.n
    for i in range(a):p.row({j*a+i:1 for j in range(b)},i/8)
    for j in range(b):p.row({j*a+i:1 for i in range(a)},-j/4)
    def lap(i,j,n):
        return 2 if i==j else -1 if (i-j)%n in (1,n-1) else 0
    for i in range(p.n):
        for j in range(i,p.n):
            v=lap(i%a,j%a,a)*lap(i//a,j//a,b)
            p.pair(i,j,v+int(decoy and i==j==8))
    return p

def epigraph(decoy):
    n,m=127,67
    w=[0. if j%5 else sign(j,3)/4 for j in range(n)]
    t=[abs(w[j])*(1+j%3) for j in range(n)]
    p=Problem(w+t+[1/16]+[0.]*(m-1))
    for i in range(m):
        j=2*n+i
        p.pair(j,j,1+i%4)
        row={j:1}
        for k in range(n):
            if not i:row[k]=(1+k%3)*sign(k,3)
            elif (i+3*k)%7==0:row[k]=sign(i,k)
        p.row(row,1/16 if not i else 0.)
    for k in range(n):
        for s in (-1,1):
            p.row({n+k:1,k:-s*(1+k%3)},1/16 if s==sign(k,3) else 0.,
                  "G",-.25 if decoy and k==0 and s==-1 else s*(1+k%3)*w[k]-t[k])
    assert all(v==0 for v in p.c[:n]+p.c[2*n:])
    return p

def ellipse(decoy):
    # Orthogonal columns. With the fixed coordinate the budget leaves
    # precisely 1/8 for the first coordinate in the minimizing direction.
    n,d=160,256
    v=[1/8+sign(i,n)/16+sign(i,n+1)/32 for i in range(d)]
    p=Problem([1/8]+[0.]*(n-1)+[1/16]+v)
    p.bounds[:n]=[(-1,1)]*n
    p.bounds[n]=(1/16,1/16)
    if decoy:p.bounds[-1]=(-1,1)
    p.c[0]=-1
    for i in range(d):
        p.row({j:-sign(i,j) for j in range(n+1)}|{n+1+i:1})
    p.row({1:1,2:-2})
    p.row({2:-1,4:2},0.,"L",.25)
    p.qc[len(p.rows)]={n+1+i:1 for i in range(d)}
    p.rows.append(("L",{},sum(z*z for z in v)))
    return p

def generate(folder,reserve=lambda tag:None):
    folder.mkdir(exist_ok=False)
    for test in (spline,box,tensor,epigraph,ellipse):
        for decoy in (False,True):
            name=test.__name__+("_changed" if decoy else "")
            mark=reserve(name)
            content,value=test(decoy).render()
            if decoy:assert value==reference
            else:reference=value
            path=folder/(name+".mps")
            with path.open("xb") as f:f.write(content)
            print(json.dumps(dict(id="test/"+name,path=path.as_posix(),sha256=sha256(content).hexdigest(),
                                  bytes=len(content),known=value,attempt=mark)),flush=True)

if __name__=="__main__":
    generate(Path(sys.argv[1]))
