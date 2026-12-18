"""Exercise recognition, original-model recovery and the ordinary LP fallback.

Run from the solver directory on one allocated GPU. All inputs are generated
and have known minima. No saved model, point or benchmark result is needed.
"""
import json
from check_timing import check_clocks
import os
from pathlib import Path
import random
import subprocess
import tempfile


def deviations(samples, degree, seed, change_cap=False):
    """Interpolate exact data with a bounded polynomial and L1 error.

    For each observation, Bx + e = b, t >= +/-e and h >= t. The planted
    coefficients make the objective zero, the global lower bound. Changing
    one coefficient to 2h >= t preserves the minimum but invalidates the
    unit-envelope recognition proof without changing dimensions or sparsity.
    """
    randomizer = random.Random(seed)
    rows, rhs, bounds = [], [], []
    columns = {"H": []}
    coefficients = (1, -0.125, 0.0625)[:degree + 1]
    for j in range(len(coefficients)):
        columns[f"X{j}"] = []
        bounds.extend([f" LO BOX X{j} -4", f" UP BOX X{j} 4"])
    for i in range(samples):
        rows.extend([f" E R{i}", f" G P{i}", f" G M{i}", f" G U{i}"])
        t = i % 7 + 1
        value = sum(a * t**j for j, a in enumerate(coefficients))
        rhs.append(f" RHS R{i} {value}")
        for j in range(len(coefficients)):
            columns[f"X{j}"].append((f"R{i}", t**j))
        columns[f"E{i}"] = [(f"R{i}", 1), (f"P{i}", 1), (f"M{i}", -1)]
        columns[f"T{i}"] = [("COST", i % 3 + 1), (f"P{i}", 1), (f"M{i}", 1), (f"U{i}", -1)]
        columns["H"].append((f"U{i}", 2 if change_cap and i == 0 else 1))
        bounds.append(f" FR BOX E{i}")
    keys = list(columns)
    if seed:
        randomizer.shuffle(keys)
        randomizer.shuffle(rows)
        randomizer.shuffle(rhs)
    cards = [f" {name} {row} {a}" for name in keys for row, a in columns[name]]
    return "\n".join([f"NAME POLY{seed}", "ROWS", " N COST", *rows, "COLUMNS", *cards,
                      "RHS", *rhs, "BOUNDS", *bounds, "ENDATA", ""])


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    check(gpu.startswith("GPU-") and "," not in gpu, "Select one allocated GPU by UUID")
    folder_bin = os.environ.get("IHPR_BIN", "cconv/gpu")
    exe = folder_bin+"/solve_gpu_lp"

    def call(*args):
        pids = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                        "--format=csv,noheader,nounits"])
        check(not pids.strip(), "GPU occupied")
        return subprocess.check_output(args, timeout=60, text=True)

    check(call(exe, "--device").strip() == gpu, "Device mismatch")
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        for samples, degree, seed, altered in [(40, 1, 0, False), (40, 1, 19, False),
                                               (67, 2, 43, False), (40, 1, 19, True)]:
            name = f"p{degree}-{samples}-{seed}-{int(altered)}"
            model, cert = folder / (name + ".mps"), folder / (name + ".sol")
            model.write_text(deviations(samples, degree, seed, altered), encoding="ascii")
            text = call(folder_bin+"/ihpr", "gpu-lp", model, "1e-6", "60", "1000000", cert)
            records = [json.loads(line.partition(" ")[2]) for line in text.splitlines()
                       if line.startswith("CC_NATIVE_RECEIPT ")]
            check(len(records) == 1, name + " receipt")
            row = records[0]
            check_clocks(text.splitlines(), row)
            check(row["gpu_uuid"] == gpu and row["native_checked"] == 1, name + " native status")
            check(row["solve_clock"] == "launch_to_recovered_device_less_exclusive_read_and_upload" and
                  0 < row["upload_s"] + row["device_s"] <= row["call_s"] and row["solve_s"] >= row["device_s"] and
                  min(row["read_s"], row["upload_s"], row["solve_s"]) > 0, name + " timing")
            used = "Presolved (boxed LAD certificate)" in text
            check(used == (not altered), name + " incorrect recognition")
            replay = json.loads(call(folder_bin+"/replay", model, cert, "1e-6"))
            check(replay["checked"] and replay["pass"] and replay["direct_pass"], name + " replay")
            check(abs(replay["objective"]) < 1e-5, name + " objective")
            print(json.dumps(dict(label=name, structural=used, objective=replay["objective"],
                                  stop=replay["stop"], iterations=row["iter"])), flush=True)


if __name__ == "__main__":
    run()
