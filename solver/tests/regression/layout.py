"""Resolve includes from the including file through headers and inline bodies."""
from pathlib import Path
import posixpath as posix, re, subprocess, tempfile
root=Path(__file__).resolve().parents[2]
manifest={line.split('  ',1)[1] for line in (root/'SOURCE.sha256').read_text().splitlines()}
files={k for k in manifest if k.endswith(('.cu','.c','.cpp','.hpp','.cuh','.h','.inc'))}
expected=set('Makefile README.md LICENSE SOURCE.sha256 solve.sh include app src third_party tools tests benchmarks mk docs'.split())
assert {p.split('/')[0] for p in manifest}|{'SOURCE.sha256'} == expected
# Resolve both old and new include paths even on a fresh unpack without aliases.
with tempfile.TemporaryDirectory() as d:
    subprocess.run(['sh','mk/compat.sh',d],cwd=root,check=True)
    generated={p.relative_to(d).as_posix():p.read_text() for p in Path(d).rglob('*')
               if p.suffix in ('.h','.hpp')}
assert len(generated)==26,sorted(generated)
assert all(k.startswith("include/ihpr/") for k in manifest if k.startswith("include/"))
assert not manifest.intersection(generated)
assert {f"include/ihpr/{f}.h" for f in ("lp","qp","conic")} <= manifest
for k,body in generated.items():
    if (root/k).exists():assert (root/k).read_text()==body,k
files.update(generated)
external=['third_party/GPU-Preprocessor/lp/include']+['third_party/PSLP/include/'+d for d in ('PSLP','core','data_structures','explorers')]
edges={}
def read(k):return generated[k] if k in generated else (root/k).read_text(encoding='utf8')
for k in sorted(files):
    edges[k]=set()
    if k.startswith('third_party/') or k=='tests/unit/path_host.cpp':continue
    if k=='tests/compatibility/client.cpp':
        for q in re.findall(r'^#include [<"]([^>"]+)[>"]',read(k),re.M):
            if q in ('cstdio','cstddef'):continue
            hit=next((d+'/'+q for d in ['cconv/device','hpr_lp/include','include'] if d+'/'+q in files),None)
            assert hit,q
            edges[k].add(hit)
        continue
    for quoted in re.findall(r'^\s*#\s*include\s+"([^"]+)"',read(k),re.M):
        names=[posix.normpath(posix.join(d,quoted)) for d in [posix.dirname(k)]+external]
        targets=[p for p in names if p in files]
        assert targets,(k,quoted)
        edges[k].add(targets[0])
def closure(k,stop=()):
    seen=set()
    todo=[k]
    while todo:
        t=todo.pop()
        if t in seen or t.startswith(stop):continue
        seen.add(t)
        todo.extend(edges[t])
    return seen
def forbid(k,prefix,stop=()):
    bad=[t for t in closure(k,stop) if t.startswith(prefix)]
    assert not bad,(k,bad)
for k in edges:
    if k.startswith(('src/gpu/','src/numerics/')):
        forbid(k,('src/reporting/','src/driver/','src/lp/','src/qp/','src/conic/','src/api/','app/'))
        assert 'ihpr_console' not in read(k)
    if k.startswith('src/conic/'):forbid(k,('src/qp/','src/lp/'))
    if k.startswith('src/qp/'):
        forbid(k,'src/lp/')
        forbid(k,'src/conic/','src/qp/conic_bridge/')
    if k.startswith('src/lp/'):forbid(k,('src/conic/','src/qp/'))
    if k.startswith(('cconv/','hpr_lp/')):
        assert len(edges[k])==1 and len(read(k).splitlines())==2,k
        assert next(iter(edges[k])).startswith("include/ihpr/"),k
    if k in manifest and k.startswith(('app/','src/','include/','tools/')):
        assert not closure(k).intersection(generated),k
    if k in manifest and k.startswith('include/'):
        assert all(t.startswith('include/ihpr/') for t in closure(k)),k
for f in ('lp','qp','conic'):
    family='src/'+f+'/'
    assert family+'solve.cu' in files
    for part in ('state/model.cuh','state/session.inc.cu','dispatch/selection.inc.cu',
                 'presolve/unit_screen.inc.cu','postsolve/recover.inc.cu','verification/audit.inc.cu'):
        assert family+part in manifest,(family,part)
    assert any(p.startswith(family+'hpr/loop.') for p in manifest)
    for stage in 'state dispatch presolve scaling hpr corrections postsolve verification kernels'.split():
        assert any(p.startswith(family+stage+'/') for p in files),(f,stage)
for k in ('tools/verify/check_cone.cpp','tools/verify/direct_ray.cpp'):
    forbid(k,('src/lp/','src/conic/','src/qp/'))
for k in ('tools/verify/check_lp.cpp','tools/verify/replay.cu'):
    forbid(k,('src/qp/verification/','src/conic/verification/','src/lp/verification/file_point.inc','src/lp/verification/guard.inc.cu'))
assert not any('$(MAKE)' in read(k) for k in manifest if k.endswith('.mk') or k=='Makefile')
print(len(files),'C/C++/CUDA files,',sum(map(len,edges.values())),'resolved local edges, transitive boundaries OK')
