"""Standalone iHPR smoke tests. Run using make check with one visible GPU."""
from pathlib import Path
import json
from check_timing import check_clocks
import math
import subprocess
import sys
import tempfile


def require(ok, label):
    if not ok:
        raise RuntimeError(f"iHPR test failed on {label}")


def run(bin_dir, out, invoke):
    tests = Path(__file__).resolve().parents[1] / "fixtures"
    cli = bin_dir / "ihpr"
    release = invoke([cli, "--version"]).strip()
    require(release.startswith("iHPR v"), release)
    models = {f"small{k}.mps": -2**49 for k in range(4)}
    models.update({"ball.mps": -2, "nullspace.mps": 3, "overlap.mps": -4})
    if (bin_dir / "solve_cone").is_file():
        require(invoke([bin_dir / "solve_cone", "--version"]).strip() == release, "CBF version")
        models.update({"variable.cbf": 9, "affine.cbf": 13, "rotated_pair.cbf": 2.5})
    for name, value in models.items():
        inp = tests / Path(name).suffix[1:] / name
        point = out / (name + ".point")
        lines = invoke([cli, inp, point]).splitlines()
        receipt = json.loads(next(s[11:] for s in lines if s.startswith("CC_RECEIPT ")))
        check_clocks(lines, receipt)
        require(receipt["solver"] + " v" + receipt["version"] == release, name)
        require(receipt["native_status"] == "OPTIMAL", name)
        require(receipt["solve_clock"] == "launch_to_recovered_device_less_exclusive_read_and_upload" and
                all(0 < receipt[k] < float("inf") for k in ("read_s", "upload_s", "solve_s")), name)
        require(math.isclose(receipt["objective"], value, rel_tol=2e-6), name)
        qp = inp.suffix == ".mps"
        checker = bin_dir / ("replay" if qp else "check_cone")
        report = json.loads(invoke([checker, inp, point, "1e-6"]).splitlines()[-1])
        keys = ("eta_p", "eta_d", "eta_gap") if qp else ("rp", "rd", "rg")
        require(report["pass"] and all(0 <= report[k] <= 1e-6 for k in keys), name)
        if not qp:
            require(report["finite_support"], name)
    return len(models)


def operators(bin_dir, invoke):
    def check(cmd):
        require(json.loads(invoke(cmd).splitlines()[-1])["bad"] == 0, cmd)
    for k in range(11):
        check([bin_dir / "test_guard", str(k)])
    fixtures = tests / "mps"
    for inp in sorted(fixtures.glob("*.mps.txt")):
        check([bin_dir / "test_api", inp])
        for method in range(9):
            check([bin_dir / "test_maps", str(method), inp])


if __name__ == "__main__":
    def invoke(cmd):
        return subprocess.check_output(cmd, text=True)
    folder = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        count = run(folder, Path(tmp), invoke)
    operators(folder, invoke)
    print(f"Passed {count} original-model replays and all operator and API checks")
