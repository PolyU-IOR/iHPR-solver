"""Common checks on a cold public CLI call, including native failure exits."""
import json
import math


def check_clocks(lines, r, exit_code=0):
    processes = [json.loads(s.partition(" ")[2]) for s in lines if s.startswith("IHPR_PROCESS ")]
    assert len(processes) == 1
    parent = processes[0]
    assert parent["exit"] == exit_code and parent["wall_time"] > 0
    assert r["primary_clock"] == "device_plus_pre_upload_work"
    assert not r["profiling_error"] and not r["omitted_attempts"]
    if r.get("status") == "unsupported":
        assert r["solve_time"] is None and r["attempts"][-1] == "unsupported"
        return
    if r["native_status"] != "OPTIMAL" and r["solve_time"] is None:
        return
    assert r["attempts"] and parent["launch_ns"] == r["launch_ns"]
    assert r["read_time"] == r["read_s"] and r["upload_time"] == r["upload_s"]
    span = (r["recovered_ns"] - r["launch_ns"]) * 1e-9
    assert 0 < r["device_s"] <= r["solve_time"] <= r["solve_s"] + 1e-8
    assert 0 <= r["pre_upload_work"] and r["solve_time"] == r["device_s"] + r["pre_upload_work"]
    assert 0 <= r["read_overlap_s"] <= min(r["context_s"], r["read_time"]) + 1e-9
    assert math.isclose(r["solve_s"], span - r["read_time"] + r["read_overlap_s"] - r["upload_time"],
                        abs_tol=1e-8)
    assert span <= parent["wall_time"] and r["upload_time"] > 0
    if "external_additions_s" in r:
        assert r["pre_upload_work"] >= r["external_additions_s"]
    for entry in r["work"].values():
        assert entry["count"] >= 0 and (entry["seconds"] is None or entry["seconds"] >= 0)
