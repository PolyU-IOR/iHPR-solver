"""Run with python3 tests/regression/console_cadence.py [new evidence directory]."""
import json,math,os,re,subprocess as sp,sys,tempfile
from pathlib import Path
here=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else None
if out:out.mkdir(exist_ok=False)
results={}
def save(name,body):
    if out:(out/name).write_bytes(body.encode('utf8'))
def build(name):
    binary=Path(tmp)/(name+'.exe')
    sp.run([os.getenv('CXX','g++'),'-std=c++17','-Wall','-Wextra','-O2',
            str(here/(name+'.cpp')),'-o',str(binary)],check=True)
    return binary
def render(name,*args,level=None,width=110,interval=None,exe=None):
    env={k:v for k,v in os.environ.items() if not k.startswith('IHPR_LOG_')}
    for k,v in [('LEVEL',level),('INTERVAL',interval),('WIDTH',width)]:
        if v is not None:env['IHPR_LOG_'+k]=str(v)
    text=sp.check_output([str(exe or binary),*args],env=env).decode('utf8').replace('\r\n','\n')
    save(name+'.txt',text)
    assert all(len(s)<=width for s in text.splitlines()),name
    rows=[]
    lines=text.splitlines()
    bars=[15,35,55]+([90] if width>=110 else [])
    for ix,s in enumerate(lines):
        if '│' in s:
            if 'Primal obj' in s:continue
            assert [i for i,c in enumerate(s) if c=='│']==bars,s
            if 'Primal Residual' in s or 'Phase' in s:
                if 'Phase' in s:
                    assert s.count('Relative')==2 and s.count('Absolute')==2 and 'Solve (s)' in s
                    assert 'Dual Residual' in lines[ix-1] and 'Primal Residual' in lines[ix-1]
                continue
            first,primal,dual,*objectives,end=s.split('│')
            phase,k=first.split()
            p,ap=primal.split()
            d,ad=dual.split()
            if objectives:po,do=objectives[0].split()
            else:
                _,a,b,po,c,e,do=lines[ix+1].split()
                assert (a,b,c,e)==('Primal','obj','Dual','obj')
            g,t=end.split()
            rows.append((phase,int(k),p,ap,d,ad,po,do,g,t))
        if '┼' in s:assert [i for i,c in enumerate(s) if c=='┼']==bars,s
    results[name]=len(rows)
    if level==0:assert not text
    elif exe is not None:
        # These fixtures have no common offset. Check the displayed values
        # independently, allowing for rounding in the two objective columns.
        for phase,k,p,ap,d,ad,po,do,g,t in rows:
            if po=='—':continue
            P,D=float(po),float(do)
            gap=abs(P-D)/(1+max(abs(P),abs(D)))
            assert math.isclose(float(g),gap,rel_tol=.0051,abs_tol=1.1e-8),(phase,k,po,do,g)
    elif exe is None:
        assert text.count('OPTIMAL')==1
        assert 'VERIFIED' in text and '3.00e-08' in text
        for token in ['Factors','Linear solves','Correction trials','Linear iterations','Regularization']:
            assert (token in text)==(level==3),(name,token)
        assert all(v in text for v in ['Primal relative','Primal absolute','Dual relative','Dual absolute'])
        for phase,k,*metrics,t in rows:
            missing=name=='screen' and (k==0 if phase=='HPR' else k not in [2,25,27])
            assert metrics==(['—']*7 if missing else ['1.00e-09','1.00e-05','2.00e-09','2.00e-04',
                                                     '+1.00000003e+02','+1.00000000e+02','3.00e-08']),metrics
    return [(x[0],x[1]) for x in rows],text
def phase(name,numbers):return [(name,k) for k in numbers]
with tempfile.TemporaryDirectory(dir=out) as tmp:
    binary=build('console_cadence')
    old=build('console_test')
    h=[*range(0,1001,100),*range(2000,10001,1000),*range(20000,100001,10000),200000,200013]
    n=[*range(1,21),*range(25,101,5),*range(110,1001,10),1100,1200,1241]
    i=[*range(1,21),*range(25,101,5),110,114]
    assert render('default')[0]==phase('HPR',h)+phase('Newton',n)+phase('IPM',i)
    assert render('screen','screen')[0]==phase('HPR',[0,100,115])+phase('Newton',[*range(1,21),25,27])
    g=phase('HPR',[0,3])+phase('Newton',[21,23])
    for level in range(4):
        assert render('gap'+str(level),'gap',level=level,width=80)[0]==(g if level>=2 else [])
    assert render('resumed','resumed')[0]==(phase('HPR',[0,104,200,227])+phase('Newton',[1,2])+
        phase('HPR',[227,300,303])+phase('Newton',[3,4]))
    assert render('endpoints','resumed',interval=0)[0]==(phase('HPR',[0,227])+phase('Newton',[1,2])+
        phase('HPR',[227,303])+phase('Newton',[3,4]))
    assert render('fixed','gap',interval=2)[0]==phase('HPR',[0,2,3])+phase('Newton',[21,22,23])
    _,normal=render('normal','OPTIMAL',exe=old)
    assert 'VERIFIED' in normal and '8.00e-08' in normal
    for width in [24,40,79,80,109,110]:
        _,ok=render('width'+str(width),'OPTIMAL',width=width,exe=old)
        assert 'VERIFIED' in ok and '8.00e-08' in ok
        assert '+1.00000004e+04' in ok and '+9.99999960e+03' in ok
        a,t=render('overflow'+str(width),'OPTIMAL','overflow',width=width,exe=old)
        assert 'VERIFIED' not in t and 'OPTIMAL' not in t and 'POSTSOLVE_FAILED' in t
        assert 'Relative gap 1.00e+00' in ' '.join(t.split()) and t.count('1.00e+00')>=2
        assert '1.00e-201' not in t
        assert all(q in t for q in ['1.00e-125','1.00e+102','-1.00000000e-301','+1.00000000e+105'])
    for status,mode,tag in [('PRIMAL_INFEASIBLE','proof','Multiplier'),('DUAL_INFEASIBLE','dual','Direction'),
                            ('OPTIMAL','native','NATIVE ONLY'),('UNKNOWN','none','NOT CHECKED')]:
        assert tag in render(mode,status,mode,exe=old)[1]
save('observations.json',json.dumps(results,indent=2)+'\n')
print('PASS',len(results),'captures,',len(h),'HPR,',len(n),'Newton,',len(i),'IPM rows. No time trigger.')
