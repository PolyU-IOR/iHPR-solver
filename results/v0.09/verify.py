"""Recompute iHPR v0.09 KKT residuals, SGM10 summaries and archive ratios offline."""
import csv
import hashlib
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = 1e-6
CLOCKS = ("read_s", "upload_s", "solve_time_s", "startup_inclusive_s", "wall_s")
# Ordered independently of the run. Each digest binds case ID, family and MPS SHA-256.
PANELS = {
    "ASU42": "85e94127b56e95b6d5c781e710f6a9328d917f59024c197672408997559f81d0",
    "QP253": "1fcd86c71da1ed62839051080f2cb79652825e15620fdb741c15fe7f46313d64",
    "Hans49": "e639440502e2ea98beafd7c2f376c9a29676fa27ed5d88ec4d318d6bc421bacc",
}


CHECKSUMS = {
    "ASU42.csv": "fbaeb1fe9ec2d99eab77f4d9c530f567e36f970bc541391bb5b3d9c077a5386b",
    "Hans49.csv": "ff64a709d40e8b43f030942be53e1d85b41e53b6820eb1b4956cb185d667108d",
    "QP253.csv": "ec20dda185ed99574bbf8062840f8238c17d3004c48a68c14653de3f9237e59b",
    "reference/HPR-LP-C.csv": "41edae472c330f15f3887dbb726233912fc0f923390280bdbf33e8f147d3b3c0",
    "reference/HPR-QP-C.csv": "6fd80c205ee35f6d172e5bea80f21e47fc4367b19e66ac35a4d8b98774ea8fe0"
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sgm10(rows, key):
    return 10 * math.expm1(math.fsum(math.log1p(float(r[key]) / 10) for r in rows) / len(rows))


def check_panel(panel):
    rows = read(HERE / (panel + ".csv"))
    items = sorted("\t".join((r["case"], r["family"], r["model_sha256"])) for r in rows)
    require(hashlib.sha256("\n".join(items).encode()).hexdigest() == PANELS[panel], panel)
    for r in rows:
        case = r["case"]
        require(r["panel"] == panel, case)
        require(r["status"] == "OPTIMAL" and r["verified"] == "True", case)
        for key in ("model_sha256", "point_sha256", "receipt_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", r[key]), case)
        values = [float(r[k]) for k in ("eta_p", "eta_d", "eta_gap")]
        require(all(math.isfinite(x) and x >= 0 for x in values), case)
        require(max(values) == float(r["kkt"]) <= TOL, case)
        for key in CLOCKS + ("device_s", "pre_upload_s", "launch_wall_s", "context_s"):
            require(0 <= float(r[key]) <= 1000, (case, key))
        require(float(r["solve_time_s"]) == float(r["device_s"]) + float(r["pre_upload_s"]), case)
        require(float(r["solve_time_s"]) <= float(r["startup_inclusive_s"]) + 1e-6, case)
        require(float(r["startup_inclusive_s"]) <= float(r["launch_wall_s"]) <= float(r["wall_s"]) + 1e-6, case)
        require(all(math.isfinite(float(r[k])) for k in ("primal", "dual", "objective")), case)
        if panel == "Hans49":
            require(float(r["reported_s"]) + float(r["dispatch_s"]) == float(r["lp_total_s"]), case)
    return rows


def summary(data):
    all_rows = [r for panel in PANELS for r in data[panel]]
    require(len({r["model_sha256"] for r in all_rows}) == len(all_rows) == 344, "input count")
    for group, rows in [("All", all_rows), *data.items()]:
        families = sorted({r["family"] for r in rows})
        for family in families + (["All"] if len(families) > 1 else []):
            part = [r for r in rows if family == "All" or r["family"] == family]
            yield dict(panel=group, family=family, models=len(part),
                       solved=sum(r["verified"] == "True" for r in part),
                       max_kkt=max(float(r["kkt"]) for r in part),
                       **{k: sgm10(part, k) for k in CLOCKS})


def check_reference(data):
    results = HERE / "reference"
    qp = {r["model_sha256"]: r for r in read(results / "HPR-QP-C.csv")}
    lp = {r["model_sha256"]: r for r in read(results / "HPR-LP-C.csv")}
    for r in data["ASU42"]:
        ref = qp[r["model_sha256"]]
        require((ref["case"], ref["kind"], ref["status"], ref["charged_s"]) ==
                (r["reference_case"], r["family"], r["reference_status"], r["reference_wall_charged_s"]),
                r["case"])
    for r in data["Hans49"]:
        ref = lp[r["model_sha256"]]
        require((ref["case"], ref["hpr_lp_native_status"], ref["hpr_lp_total_time_s"]) ==
                (r["reference_case"], r["reference_status"], r["reference_total_s"]), r["case"])
    for name in ("QP", "QCQP", "All", "Both solved"):
        part = [r for r in data["ASU42"] if name in (r["family"], "All")
                or (name == "Both solved" and r["reference_status"] == "solved")]
        a, b = sgm10(part, "reference_wall_charged_s"), sgm10(part, "wall_s")
        print(f"ASU42 {name} wall   {a:.4f} / {b:.4f} = {a / b:.2f}x")
    a, b = (sgm10(data["Hans49"], k) for k in ("reference_total_s", "lp_total_s"))
    print(f"Hans49 LP total   {a:.6f} / {b:.6f} = {a / b:.2f}x")


def main():
    for name, digest in CHECKSUMS.items():
        content = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(content).hexdigest() == digest, name)
    data = {panel: check_panel(panel) for panel in PANELS}
    actual = list(summary(data))
    saved = read(HERE / "summary.csv")
    require(len(actual) == len(saved), "summary row count")
    for result, row in zip(actual, saved):
        require(row.keys() == result.keys(), "summary columns")
        for key, value in result.items():
            if isinstance(value, float):
                require(math.isclose(float(row[key]), value, rel_tol=1e-12), (row["panel"], key))
            else:
                require(row[key] == str(value), (row["panel"], key))
        print(f"{row['panel']:6} {row['family']:4} {row['solved']:>3}/{row['models']:<3} "
              f"KKT {result['max_kkt']:.5g}  solve {result['solve_time_s']:.6f}  "
              f"startup inclusive {result['startup_inclusive_s']:.6f}  wall {result['wall_s']:.6f}")
    check_reference(data)


if __name__ == "__main__":
    main()
