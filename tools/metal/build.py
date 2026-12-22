#!/usr/bin/env python3
"""Build a standalone, experimental Apple Silicon Bob. Nothing is installed."""
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from compat import convert

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "target" / "bob-metal"


def prepare(work):
    # All edits apply to temporary Rust files. Bob's Rattle inputs and its
    # Bazel build, proofs and release binary are never modified.
    modules = {p.stem: p for p in (ROOT / "src").glob("*.rt")}
    modules["kernel"] = ROOT / "kernel/src/lib.rt"
    for name, path in modules.items():
        code = convert(name, path.read_text(encoding="utf-8"))
        (work / f"{name}.rs").write_text(code, encoding="utf-8")
    (work / "cli").symlink_to(HERE, target_is_directory=True)
    (work / "render").symlink_to(HERE, target_is_directory=True)


def main():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("Run this build on an Apple Silicon Mac with a native arm64 Python.")
    for tool in ("rustc", "xcrun"):
        if not shutil.which(tool):
            sys.exit(f"Missing {tool}. See tools/metal/README.md for prerequisites.")
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="metal-", dir=OUT.parent) as tmp:
        work = Path(tmp)
        prepare(work)
        # Keep Metal source embedded for runtime compilation, so a separate
        # download of Xcode's offline shader compiler isn't required.
        for name in ("Bridge", "View"):
            subprocess.run(["xcrun", "clang", "-O3", "-Wall", "-fobjc-arc", "-arch", "arm64",
                            "-mmacosx-version-min=13.0", "-c", HERE / f"{name}.m", "-o", f"{name}.o"],
                           cwd=work, check=True)
        # Clang's runtime supplies the @available check in Bridge.m. Some
        # rustc versions pass -nodefaultlibs and omit it at link time.
        runtime = subprocess.check_output(
            ["xcrun", "clang", "-print-file-name=libclang_rt.osx.a"], text=True).strip()
        subprocess.run(["rustc", "--edition=2021", "--target=aarch64-apple-darwin", "-O",
                        "-C", "strip=symbols", "-C", "link-arg=Bridge.o", "-C", "link-arg=View.o",
                        "-C", f"link-arg={runtime}", "-l", "framework=Foundation", "-l", "framework=Metal",
                        "-l", "framework=Cocoa", "-l", "framework=QuartzCore", "-l", "objc",
                        "main.rs", "-o", "bob-metal"], cwd=work, check=True,
                       env={**os.environ, "MACOSX_DEPLOYMENT_TARGET": "13.0"})
        (work / "bob-metal").replace(OUT)
    print(f"Built {OUT}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Metal build failed: {error}")
