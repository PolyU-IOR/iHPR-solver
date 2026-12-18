"""Check argument forwarding and child exits without initializing a device."""
from pathlib import Path
import tempfile, os, subprocess as sp, json, shutil
root=Path(__file__).resolve().parents[2]
def run():
    with tempfile.TemporaryDirectory() as d:
        bin=Path(d)/'cconv/gpu'
        bin.mkdir(parents=True)
        cmd=bin/'ihpr'
        cmd.write_bytes(b''.join((root/p).read_bytes() for p in ['app/options.sh','src/driver/modes.sh','app/exec.sh']))
        cmd.chmod(0o755)
        # Observe both the child and flags forwarded by the actual shell.
        for name in ['launch','solve_gpu','solve_cone','solve_gpu_lp']:
            f=bin/name
            f.write_text('#!/usr/bin/env python3\nimport json,sys,os\nprint(json.dumps([sys.argv,os.getenv("IHPR_LOG_LEVEL")]))\nsys.exit(17)\n')
            f.chmod(0o755)
        def check(args,code,engine=None,tail=None,level=None):
            p=sp.run([cmd,*args],capture_output=True,env={k:v for k,v in os.environ.items() if not k.startswith('IHPR_LOG_')})
            assert p.returncode==code,(args,p.stderr)
            if engine:
                a,l=json.loads(p.stdout)
                assert a==[str(bin/'launch'),str(bin/engine),*tail] and l==level,(a,l)
        check([],2)
        check(['--help'],0)
        check(['--log-level','x','a.MPS'],2)
        check(['a.qps'],2)
        default=['1e-6','1000','2147483647']
        for f,method,exe in [('a b.MpS','gpu-auto-lp','solve_gpu_lp'),('a.cBf','hpr','solve_cone')]:
            check(['--log_level=3',f,'new file'],17,exe,[method,f,*default,'new file'],'3')
        for exe,modes in [('solve_gpu_lp','gpu-auto-lp gpu-prefix gpu-lp gpu-lp-extended'),
                          ('solve_gpu','gpu gpu-metric gpu-d1 gpu-d1-block gpu-hpr gpu-plain'),
                          ('solve_cone','hpr hpr-pure matrix-free')]:
            for mode in modes.split():
                args=[mode,'file','1e-8','7','42']
                check(args,17,exe,args)
        (bin/'solve_gpu_lp').unlink()
        check(['x.mps'],17,'solve_gpu',['gpu','x.mps',*default])
        check(['gpu-lp','x.mps',*default],2)
        (bin/'solve_cone').unlink()
        check(['x.cbf'],2)
        wrapper=Path(d)/'solve.sh'
        shutil.copyfile(root/'solve.sh',wrapper)
        out=Path(d)/'keep'
        out.write_bytes(b'protected')
        p=sp.run(['bash',wrapper,'x.mps',out],capture_output=True)
        assert p.returncode==2 and out.read_bytes()==b'protected'
        p=sp.run(['bash',wrapper,'x.mps'],capture_output=True)
        assert p.returncode==17 and json.loads(p.stdout)[0]==[str(bin/'solve_gpu'),'gpu','x.mps',*default]
        # Materialize the source launcher in a scratch directory even before make.
        tree=Path(d)/'source with spaces'
        tree.mkdir()
        link=Path(d)/'linked destination'
        link.symlink_to(tree,target_is_directory=True)
        assert sp.run(['sh','mk/compat.sh',link],cwd=root,capture_output=True).returncode!=0
        assert not any(tree.iterdir())
        for f in ('app/options.sh','src/driver/modes.sh','app/exec.sh','tests/__init__.py'):
            (tree/f).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(root/f,tree/f)
        def generate():
            return sp.run(['sh','mk/compat.sh',tree],cwd=root,capture_output=True)
        assert generate().returncode==0
        assert generate().returncode==0
        help_text=sp.check_output([cmd,'--help'])
        assert sp.check_output(['sh',tree/'ihpr.sh','--help'])==help_text
        if (root/'ihpr.sh').exists():
            assert sp.check_output(['sh',root/'ihpr.sh','--help'])==help_text
        assert b'--out' in sp.check_output(['python3','-B',tree/'lp_smoke.py','--help'])
        sp.run(['python3','-B','-c','import lp_smoke as m; m.subprocess=object(); '
                'assert m.run.__globals__["subprocess"] is m.subprocess'],cwd=tree,check=True)
        edited=tree/'cconv/device/input.h'
        edited.write_bytes(b'local edit')
        assert generate().returncode!=0 and edited.read_bytes()==b'local edit'
        edited.unlink()
        edited.symlink_to(out)
        assert generate().returncode!=0 and out.read_bytes()==b'protected'
        print('Launcher modes, custom limits, missing engines, exit codes and legacy wrapper passed')
if __name__=='__main__':run()
