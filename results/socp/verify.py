"""Check the saved CBLIB72 comparison. Pass --write to rebuild its summary and chart."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "9aa61abd6d066cf0575c710ab8fb829e18ae59aad0c43018480a1d511b7cfc8e"
CAP = 1000
TOL = 1e-6


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sgm10(times):
    return 10 * math.expm1(math.fsum(math.log1p(t / 10) for t in times) / len(times))


def primary(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["panel"] == "primary" and r["build"] == "v0.09"]
    require(len(rows) == len({r["model"] for r in rows}) == 72, filename)
    return {r["model"]: r for r in rows}


def compare():
    data = (HERE / "comparison.csv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == ARCHIVE_SHA256, "Archive checksum")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    for key in ("model", "input_sha256"):
        require(len(rows) == len({r[key] for r in rows}) == 72, key)

    timings = primary("timings.csv")
    checks = primary("validation.csv")
    times = []
    optima = 0
    for r in rows:
        name = r["model"]
        t, v = timings[name], checks[name]
        require(t["input_sha256"] == r["input_sha256"] and t["verified"] == "1", name)
        require(t["status"] == v["status"] == r["ihpr_status"], name)
        require(t["wall_s"] == r["ihpr_wall_s"], name)
        for field in ("max_rel_primal", "max_rel_dual", "max_rel_gap", "complementarity",
                      "ray_cost_upper", "ray_direct_cost", "ray_max_abs_Ad"):
            require(v[field] == r[field], (name, field))
        baseline = float(r["hpr_socp_wall_s"])
        ihpr = float(r["ihpr_wall_s"])
        require(0 < ihpr <= CAP and math.isfinite(baseline) and baseline > 0, name)
        if r["ihpr_status"] == "OPTIMAL":
            require(r["hpr_socp_status"] == "OPTIMAL" and baseline <= CAP, name)
            for key in ("max_rel_primal", "max_rel_dual", "max_rel_gap"):
                require(0 <= float(r[key]) <= TOL, name)
            optima += 1
        else:
            require(name == "2013i_wbNRL" and r["ihpr_status"] == "DUAL_INFEASIBLE", name)
            require(r["hpr_socp_status"] == "TIMEOUT" and baseline >= CAP, name)
            require(float(r["ray_cost_upper"]) < 0 and float(r["ray_direct_cost"]) < 0, name)
            require(0 <= float(r["ray_max_abs_Ad"]) <= TOL, name)
            baseline = CAP
        times.append((baseline, ihpr))
    require(optima == 71, "Expected 71 optima and one certificate")
    a, b = (sgm10(column) for column in zip(*times))
    return a, b, a / b


def summary(result):
    a, b, ratio = result
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["group", "n", "hpr_socp_sgm10_s", "ihpr_sgm10_s", "ratio"])
    writer.writerow(["CBLIB72", 72, f"{a:.6f}", f"{b:.6f}", f"{ratio:.6f}"])
    return stream.getvalue()


def chart(result):
    baseline, ihpr, ratio = result
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1120", height="326",
                     viewBox="0 0 1120 326", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "iHPR vs. HPR-SOCP-C v0.1.0 on CBLIB72"
    ET.SubElement(svg, "desc", id="desc").text = (
        f"Wall-time SGM10 was {baseline:.4f} s for HPR-SOCP-C and {ihpr:.4f} s for iHPR, "
        f"a ratio of {ratio:.2f}× on CBLIB72. Both solvers reported 71 optima. "
        "iHPR also verified one dual-infeasibility certificate where HPR-SOCP-C timed out."
    )
    g = ET.SubElement(svg, "g", **{"font-family": "Arial, Helvetica, sans-serif"})
    ink, muted, blue = "#122941", "#4c6077", "#3559c8"

    def rect(x, y, w, h, color, radius=0):
        ET.SubElement(g, "rect", x=f"{x:g}", y=str(y), width=f"{w:g}", height=str(h),
                      fill=color, rx=str(radius))

    def text(x, y, label, size=19, color=muted, bold=False, align="start"):
        node = ET.SubElement(g, "text", x=str(x), y=str(y), fill=color,
                             **{"font-size": str(size), "text-anchor": align,
                                "font-weight": "700" if bold else "400"})
        node.text = label

    rect(0, 0, 1120, 326, "#fff")
    rect(0, 0, 1120, 109, "#0e233b")
    rect(0, 0, 7, 109, "#2acab1")
    text(32, 47, "SGM10 speedup over HPR-SOCP-C", 28, "#fff", True)
    text(33, 81, "NVIDIA H100 PCIe · Conic Benchmark Library · 72 SOCPs", 18, "#c8d8e9")
    for y, solver, color, outcome in [(43, "HPR-SOCP-C", "#aac5e6", "71/72 optimal"),
                                       (82, "iHPR", "#43dabc", "72/72 verified")]:
        text(532, y, solver, 18, "#fff", True)
        for j in range(72):
            fill = color if j < 71 else ("#526b85" if solver == "HPR-SOCP-C" else "#ffd078")
            rect(666 + 4 * j, y - 16, 3, 17, fill, 0.5)
        text(1088, y, outcome, 19, "#fff", True, "end")

    text(30, 148, "Problem set", bold=True)
    text(287, 148, "HPR-SOCP-C (s)", bold=True, align="middle")
    text(429, 148, "iHPR (s)", bold=True, align="middle")
    text(512, 148, "HPR-SOCP-C SGM10 / iHPR SGM10", bold=True)
    text(1090, 148, "Higher is faster", 18, align="end")
    rect(1, 169, 1118, 62, "#eef5fc")
    rect(1, 169, 6, 62, blue)
    ET.SubElement(g, "path", d="M0 169 H1120 M20 231 H1100", stroke="#d5dfe8")
    origin, step = 512, 492 / 8
    for tick in range(0, 9, 2):
        x = origin + step * tick
        ET.SubElement(g, "path", d=f"M{x} 169 V231", stroke="#d8e1eb" if tick else "#b3c4d6")
        text(x, 259, f"{tick}×", 18, align="middle")
    text(29, 208, "CBLIB72", 21, ink, True)
    text(287, 208, f"{baseline:.4f}", 23, ink, True, "middle")
    text(429, 208, f"{ihpr:.4f}", 23, "#254bb5", True, "middle")
    rect(origin, 188, ratio * step, 24, blue, 3)
    text(round(origin + ratio * step + 11, 3), 208, f"{ratio:.2f}×", 22, "#254bb5", True)
    rect(1, 274, 1118, 51, "#f1f5f9")
    text(30, 306, "HPR-SOCP-C v0.1.0   ·   Tolerance 10⁻⁶   ·   10 s shift   ·   1,000 s per timeout")
    ET.SubElement(g, "path", d="M0.5 109 V325.5 H1119.5 V109", fill="none", stroke="#d5dfe8")
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    result = compare()
    for name, content in [("summary.csv", summary(result)), ("sgm10.svg", chart(result))]:
        path = HERE / name
        if args.write:
            path.write_text(content, encoding="utf-8", newline="\n")
        require(path.read_text(encoding="utf-8") == content, name)
    print(summary(result), end="")
