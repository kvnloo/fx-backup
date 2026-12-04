#!/usr/bin/env python3
"""Diagnostic only: the addon trained and built without outline-helpers."""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.pgso import addon  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llvm-bin", required=True)
    parser.add_argument("--output-dir", required=True, type=pathlib.Path)
    parser.add_argument("--target-flags", default="")
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    paths = addon.fresh_output(args.output_dir)
    tools = addon.Tools.discover("zig", args.llvm_bin)
    compile_argv = addon.build_control(tools, paths, addon.parse_target_flags(args.target_flags), "stable")
    addon.run_checked(addon.bitcode_argv(compile_argv, paths.bitcode), cwd=addon.REPO_ROOT, env=None,
                      timeout_s=1800, log_path=paths.logs / "emit-bitcode.json")
    addon.build_instrumented(tools, paths, compile_argv)
    addon.train(tools, paths)
    addon.build_candidate(tools, paths, compile_argv, paths.profile)
    control_b = paths.root / "control-b" / "libfx.node"
    control_b.parent.mkdir(parents=True)
    shutil.copyfile(paths.control, control_b)
    addons = {"control": paths.control, "control-b": control_b, "no-helpers": paths.candidate}
    paths.home.mkdir(parents=True, exist_ok=True)
    measured = addon.measure_once(paths, addons, args.rounds, "diag2")
    report = {
        "sizes": {name: path.stat().st_size for name, path in addons.items()},
        "median_round_ratios": {name: addon.median_round_ratios(measured["control"], measured[name]) for name in addons if name != "control"},
    }
    (paths.root / "diag.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
