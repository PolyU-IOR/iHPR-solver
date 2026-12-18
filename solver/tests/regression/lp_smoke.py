#!/usr/bin/env python3
"""Exercise the optional LP interface and the unchanged general GPU policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

if __package__:
    from .check_timing import check_clocks
else:
    from check_timing import check_clocks

BIN = Path(os.environ.get("IHPR_BIN", "cconv/gpu"))
EXE = BIN/"solve_gpu_lp"
REPLAY = BIN/"replay"
FIXTURES = Path("tests/fixtures/mps")
MIXED = """NAME MIXED
ROWS
 N OBJ
 G MINR
 E EQ
 L RNG
COLUMNS
 X MINR 1 OBJ 1
 X EQ 1 RNG 2
 Y EQ 1 RNG 1
 Y OBJ -1
 Z MINR -1 OBJ 2
RHS
 B MINR 1 EQ 4
 B RNG 9 OBJ -7
RANGES
 D RNG 4
BOUNDS
 FR B X
 UP B Y 3
 FX B Z 1
ENDATA
"""
DEGENERATE = """NAME DEGENERATE
ROWS
 N COST
 E TOTAL
 G LOW
 L HIGH
COLUMNS
 X COST 1 TOTAL 1
 X LOW 0.001 HIGH 1000
 Y COST 1 TOTAL 1
 Y LOW 0.001 HIGH 1000
RHS
 B TOTAL 3 LOW 0.003
 B HIGH 3000
BOUNDS
 UP BOX X 3
 UP BOX Y 3
ENDATA
"""


def require(ok, label):
    if not ok:
        raise ValueError(label)


def run(folder):
    def call(label, args, rc=0):
        args = list(map(str, args))
        active = subprocess.check_output(["nvidia-smi", "-i", gpu,
            "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
        require(not active.strip(), "GPU occupied")
        tick = time.monotonic()
        proc = subprocess.run(args, capture_output=True, timeout=30, check=False)
        elapsed = time.monotonic()-tick
        with (folder/(label+".out")).open("xb") as f:
            f.write(proc.stdout)
        with (folder/(label+".err")).open("xb") as f:
            f.write(proc.stderr)
        print(json.dumps(dict(label=label, command=args, exit=proc.returncode, wall=elapsed,
              stdout=hashlib.sha256(proc.stdout).hexdigest(),
              stderr=hashlib.sha256(proc.stderr).hexdigest())), flush=True)
        require(proc.returncode == rc, label+" exit")
        return proc.stdout.decode()

    def once(label, mode, model, prefix, cap="60", steps="1000000", rc=0):
        cert = folder/(label+".sol")
        output = call(label, [BIN/"ihpr", mode, model, "1e-6", cap, steps, cert], rc)
        rows = [json.loads(t[len(prefix):]) for t in output.splitlines() if t.startswith(prefix)]
        require(len(rows) == 1 and rows[0]["gpu_uuid"] == gpu, label+" receipt")
        check_clocks(output.splitlines(), rows[0], rc)
        return rows[0], cert

    def replay(label, model, cert, expected):
        q = json.loads(call(label+"-replay", [REPLAY, model, cert, "1e-6"]))
        require(q["checked"] and q["pass"] and q["direct_pass"], label+" replay")
        require(abs(q["objective"]-expected) <= 1e-5*(1+abs(expected)), label+" objective")

    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    require(gpu.startswith("GPU-") and "," not in gpu, "one allocated GPU UUID required")
    require(call("device", [EXE, "--device"]).strip() == gpu, "wrong GPU")
    native, general = "CC_NATIVE_RECEIPT ", "CC_RECEIPT "
    lp = FIXTURES/"lp.mps.txt"
    mixed = folder/"mixed.mps"
    mixed.write_text(MIXED)
    degen = folder/"degenerate.mps"
    degen.write_text(DEGENERATE)
    late = folder/"late.mps"
    late.write_text(MIXED.replace(" N OBJ\n", "").replace(" E EQ\n", " E EQ\n N OBJ\n"))
    for tag, file, expected in [("lp", lp, 2.), ("mixed", mixed, 9.), ("degenerate", degen, 3.), ("late", late, 9.)]:
        for mode in ["gpu-lp", "gpu-auto-lp"]:
            label = tag+"-"+mode
            r, cert = once(label, mode, file, native)
            require(r["requested"] == mode and r["selected"] == r["finish"] == "hpr_lp", label)
            require(r["status"] == "solved" and r["native_checked"] == 1 and r["checked"] == 0, label)
            require(r["solution_format"] == "FP64" and
                    r["stop"] == max(r[k] for k in ("eta_p", "eta_d", "eta_gap")) <= 1e-6, label+" lifted")
            require(r["solve_clock"] == "launch_to_recovered_device_less_exclusive_read_and_upload" and
                    min(r["read_s"], r["upload_s"], r["solve_s"]) > 0 and
                    r["upload_s"] + r["device_s"] <= r["call_s"] and r["solve_s"] >= r["device_s"], label+" timing")
            require(r["external_additions_s"] >= 0 and r["reported_s"] >= 0, label)
            require(abs(r["objective"]-expected) < 1e-5*(1+abs(expected)), label)
            require(cert.stat().st_size == 16+8*(2*r["n"]+r["m"]), label+" size")
            replay(label, file, cert, expected)
    triangle = folder/"triangular.mps"
    triangle.write_text((FIXTURES/"freebox.mps.txt").read_text().replace("QMATRIX", "QUADOBJ"))
    for tag, target in [("freebox", -8.), ("triangular", -8.), ("singular", -6.), ("cone", -1.)]:
        file = triangle if tag == "triangular" else FIXTURES/(tag+".mps.txt")
        r, cert = once(tag, "gpu-auto-lp", file, general)
        require(r["requested"] == "gpu-auto-lp" and r["fallback"] == "quadratic", tag)
        require(r["status"] == "solved" and r["checked"] and r["confirmations"] > r["unconfirmed"], tag)
        require(r["solve_clock"] == "launch_to_recovered_device_less_exclusive_read_and_upload" and
                min(r["read_s"], r["upload_s"], r["solve_s"]) > 0, tag+" fallback timing")
        replay(tag, file, cert, target)
        r, cert = once(tag+"-explicit", "gpu-lp", file, native, rc=3)
        require(r["status"] == "unsupported" and not cert.exists(), tag+" guard")
    for tag, card in [("other", "CSECTION LORENTZ\n X 1"), ("integer", "BOUNDS\n BV BOX X")]:
        path = folder/(tag+".mps")
        path.write_text(lp.read_text().split("BOUNDS")[0]+card+"\nENDATA\n")
        r, cert = once(tag, "gpu-lp", path, native, rc=3)
        require(r["status"] == "unsupported" and not cert.exists(), tag+" guard")
        r, cert = once(tag+"-auto", "gpu-auto-lp", path, general)
        require(r["status"] == "error" and not cert.exists(), tag+" relaxation")
    r, cert = once("prefix", "gpu-prefix", lp, general)
    require(r["checked"] and not r["corrections"] and r["solve_s"] >= r["device_s"], "adaptive prefix")
    replay("prefix", lp, cert, 2.)

    zero = folder/"zero-q.mps"
    zero.write_text(lp.read_text().replace("ENDATA", "QMATRIX\n X X 0\nENDATA"))
    r, cert = once("zero-q", "gpu-auto-lp", zero, general)
    require(r["fallback"] == "quadratic" and r["checked"], "zero-valued section")
    replay("zero-q", zero, cert, 2.)
    r, cert = once("time", "gpu-auto-lp", mixed, native, cap="1e-12")
    require(r["status"] == "timeout" and not cert.exists(), "deadline")
    r, _ = once("steps", "gpu-auto-lp", mixed, native, steps="1")
    require(r["status"] == "limit" and r["iter"] <= 1 and not r["native_checked"], "step cap")
    good = folder/"lp-gpu-lp.sol"
    before = good.read_bytes()
    call("existing", [EXE, "gpu-lp", lp, "1e-6", "60", "1000000", good], rc=2)
    require(good.read_bytes() == before, "existing certificate overwritten")
    bad = folder/"corrupt.sol"
    bad.write_bytes(before[:16]+struct.pack("<d", -100.)+before[24:])
    q = json.loads(call("bad-point", [REPLAY, lp, bad, "1e-6"], rc=1))
    require(q["checked"] and not q["pass"] and not q["direct_pass"], "bad point accepted")
    print(json.dumps(dict(result="pass", scope="LP routing and recovery")), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.out:
        args.out.mkdir()
        run(args.out)
    else:
        with tempfile.TemporaryDirectory() as temp:
            run(Path(temp))


if __name__ == "__main__":
    main()
