"""Compile detached public headers, then the original source spellings."""
from itertools import permutations
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def public(root):
    compiler = sys.argv[1]
    sdk = root / "public"
    for row in Path("SOURCE.sha256").read_text().splitlines():
        _, name = row.split("  ", 1)
        if name.startswith("include/"):
            dest = sdk / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, dest)

    cases = []
    headers = sorted((sdk / "include/ihpr").rglob("*"))
    for file in headers:
        if file.is_file():
            cases.append([file.relative_to(sdk / "include").as_posix()])
    families = ["ihpr/lp.h", "ihpr/qp.h", "ihpr/conic.h"]
    for names in permutations(families):
        cases.append(["ihpr/ihpr.hpp"] + list(names) + families + ["ihpr/ihpr.hpp"])
    sources = []
    for i, names in enumerate(cases):
        file = sdk / f"client{i}.cpp"
        code = "".join(f"#include <{name}>\n" for name in names)
        if len(names) > 1:
            code += "static_assert(sizeof(HPRLP_results) && sizeof(CCGPUReport) && sizeof(conic::Report) && sizeof(ihpr::Result));\n"
        file.write_text(code)
        sources.append(file.name)
    for flags in ([], ["-DCC_DIRECT=1", "-DCC_WITH_HPRLP=1"]):
        subprocess.run([compiler, "-std=c++17", "-D_GLIBCXX_USE_CXX11_ABI=0",
                        *flags, "-Iinclude", "-fsyntax-only", *sources], cwd=sdk, check=True)
    print(len(headers) - 1, "public headers and all six orders passed in full and reduced configurations")


def legacy(root):
    subprocess.run([*sys.argv[1:], "-DIHPR_COMPAT", "-I" + str(root / "cconv/device"),
                    "-I" + str(root / "hpr_lp/include"), "-I" + str(root / "include"),
                    "-fsyntax-only", "tests/compatibility/client.cpp"], check=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        public(root)
        if "--public" not in sys.argv:
            shutil.copytree("include", root / "include")
            for name in ("src", "third_party"):
                (root / name).symlink_to(Path(name).resolve(), target_is_directory=True)
            subprocess.run(["sh", "mk/compat.sh", root], check=True)
            legacy(root)
            if Path("cconv/device/lp.hpp").is_file() or Path("hpr_lp/include/HPRLP.h").is_file():
                legacy(Path("."))
