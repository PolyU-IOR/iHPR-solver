"""Two known optima for boxed singleton elimination. No external files."""
import json
from hashlib import sha256
from pathlib import Path
if __package__:
    from .structural import Problem
else:
    from structural import Problem

def interval(changed):
    # A nonuniform grid, a zero-cost endpoint, and two genuine knots.
    n=87
    inv=[2**(i%3) for i in range(n-1)]
    slope=[((i>=17)+(i>=53)-1)/8 for i in range(n-1)]
    x=[1.]
    for a,s in zip(inv,slope):x.append(x[-1]+s/a)
    sign=[1-2*(i%2)for i in range(n-1)]
    slack=[1/8-b*s for b,s in zip(sign,slope)]
    p=Problem(x+slack)
    p.bounds[n:]=[(0.,.25)]*(n-1)
    for i in range(1,n):p.pair(i,i,1+i%3)
    for i in range(1,n-1):
        a,b=inv[i-1:i+1]
        p.row({i-1:a,i:-a-b,i+1:b},0 if i in (1,17,53) else (1+i%4)/8,"G",-1/8 if i in (17,53) else 0.)
    for i,(a,b) in enumerate(zip(inv,sign)):
        # Price signs imply z_s = -b*y is a normal in the required convention.
        y=(i==1)-(i==n-2)
        p.c[i]-=y*a
        p.c[i+1]+=y*a
        p.rows.append(("E",{i:-a,i+1:a,n+i:b},b/8))
    if changed:
        # A nonzero cost at an active lower bound must prevent elimination.
        assert not slack[58]
        p.c[n+58]=1.
    return p

def generate(folder,reserve):
    folder.mkdir(exist_ok=False)
    for changed in (False,True):
        name='interval_zero'+('_changed' if changed else '')
        mark=reserve(name)
        data,known=interval(changed).render()
        if changed:assert known==value
        else:value=known
        path=folder/(name+'.mps')
        with path.open('xb') as f:f.write(data)
        print(json.dumps(dict(id='test/'+name,path=path.as_posix(),sha256=sha256(data).hexdigest(),
                              bytes=len(data),known=known,attempt=mark)),flush=True)
