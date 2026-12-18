"""Small original-coordinate infeasibility tests. No benchmark inputs."""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from check_timing import check_clocks


def mps(primal, dual, extra):
    return f"""NAME CERT
ROWS
 N COST
 G DEMAND
 L CAP
COLUMNS
 X COST 1 DEMAND 1
 X CAP 1
 Y COST {-1 if dual else 1}
RHS
 R DEMAND {2 if primal else 0} CAP 4
BOUNDS
 UP B X 1
{extra}ENDATA
"""


def cbf(primal, dual):
    return f"""VER
3
OBJSENSE
MIN
VAR
3 2
Q 2
L+ 1
CON
1 1
L= 1
OBJACOORD
2
0 1
2 {-1 if dual else 1}
ACOORD
1
0 0 1
BCOORD
1
0 {1 if primal else -1}
"""


def run(root, folder):
    def call(args, code=0):
        proc = subprocess.run(list(map(str, args)), text=True, capture_output=True, timeout=60)
        if proc.returncode != code:
            raise RuntimeError((args, proc.returncode, proc.stderr[-500:], proc.stdout[-500:]))
        return proc.stdout.splitlines()

    def solve(label, mode, text):
        model = folder / (label + (".cbf" if mode == "hpr" else ".mps"))
        dest = folder / (label + ".out")
        model.write_text(text, encoding="ascii")
        lines = call([root/"ihpr", mode, model, "1e-6", "30", "10000", dest])
        receipt, = [json.loads(x.partition(" ")[2]) for x in lines
                    if x.startswith(("CC_NATIVE_RECEIPT ", "CC_RECEIPT "))]
        print(label, receipt["native_status"], receipt.get("attempts"), flush=True)
        check_clocks(lines, receipt)
        if receipt["native_status"] == "OPTIMAL":
            raw = dest.read_bytes()
            n, m = struct.unpack_from("<QQ", raw)
            assert (n, m) == (receipt["n"], receipt["m"])
            assert len(raw) == 16 + 8*(2*n + m)
            assert all(math.isfinite(x) for (x,) in struct.iter_unpack("<d", raw[16:]))
            checker = root/("check_cone" if mode == "hpr" else "replay")
            replay = json.loads(call([checker, model, dest, "1e-6"])[-1])
            assert replay["pass"] and replay.get("finite_support", True)
        return model, dest, receipt

    cases = [("lp", "gpu-auto-lp", ""), ("qp", "gpu", "QMATRIX\n X X 2\n"),
             ("qc", "gpu-auto-lp", "QCMATRIX CAP\n X X 1\n"), ("soc", "hpr", "")]
    for label, mode, extra in cases:
        for i, status in enumerate(("OPTIMAL", "PRIMAL_INFEASIBLE", "DUAL_INFEASIBLE",
                                    "PRIMAL_DUAL_INFEASIBLE")):
            p, d = bool(i & 1), bool(i & 2)
            text = cbf(p, d) if label == "soc" else mps(p, d, extra)
            _, path, r = solve(label + str(i), mode, text)
            assert r["native_status"] == status, r
            if i:
                w = json.loads(path.read_text())
                assert w["native_status"] == status and w["verified"] and r["iter"] == 0
                y, x = w["primal_infeasibility"], w["dual_infeasibility"]
                assert bool(y) == p and bool(x) == d
                if p:
                    assert y["value"] == (-1 if label == "soc" else 1) and y["index"] == 0
                    assert 0 < y["separation_lower"] <= 1
                if d:
                    assert x["value"] == 1 and x["index"] == (2 if label == "soc" else 1)
                    assert x["cost"] == -1 and x["curvature"] == 0

    # A descending linear term alone is insufficient with quadratic growth.
    for i, block in enumerate(("QMATRIX\n Y Y 2\n", "QCMATRIX CAP\n Y Y 1\n")):
        _, _, r = solve("curved"+str(i), "gpu", mps(False, True, block))
        assert r["native_status"] == "OPTIMAL", r

    # An exposed cone and a direction that needs two nonzero components.
    model, path, r = solve("coupled", "hpr", """VER
3
OBJSENSE
MIN
VAR
5 3
L+ 1
Q 2
Q 2
CON
2 1
L= 2
OBJACOORD
2
0 -2
3 1
ACOORD
3
0 1 1
1 0 -1
1 4 1
""")
    assert r["native_status"] == "DUAL_INFEASIBLE" and r["cost_upper"] < 0
    d = struct.unpack("<5d", path.read_bytes())
    for i, bad in enumerate(([-x for x in d], [0.]*5, [*d[:-1], float("nan")], [*d[:-1], d[-1]+.01])):
        (folder / f"bad{i}").write_bytes(struct.pack("<5d", *bad))
    for reader in ("check_ray", "direct_ray"):
        def verify(witness, code):
            return json.loads(call([root/reader, model, witness, "1e-6"], code)[-1])["verified"]
        assert verify(path, 0)
        for i in range(4):
            assert not verify(folder / f"bad{i}", 1)
    print("Verified 16 side and control cases, two curvature guards and a coupled ray with corrupted outputs.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(sys.argv[1]).resolve(), Path(temp))
