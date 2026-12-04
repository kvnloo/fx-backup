#!/usr/bin/env python3
"""Diagnostic only: which step makes a profile-guided addon slower on one runner."""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.pgso import addon  # noqa: E402

VARIANTS = {
    "final-llc-o3": {"use": addon.USE_FLAGS, "size": addon.SIZE_PASSES, "llc": ("-O=3",)},
    "plain-o3-llc-o3": {"use": ("-passes=default<O3>",), "size": (), "no_profile": True, "llc": ("-O=3",)},
}


def build_variant(tools, paths, compile_argv, name, spec):
    folder = paths.root / "v" / name
    folder.mkdir(parents=True, exist_ok=True)
    used = folder / "used.bc"
    flags = list(spec["use"])
    if not spec.get("no_profile"):
        flags.append(f"-profile-file={paths.profile}")
    addon._run(tools, (tools.llvm("opt"), *flags, paths.bitcode, "-o", used), paths, f"{name}-use")
    current = used
    for step in spec["size"]:
        out = folder / f"{step}.bc"
        addon._ir_size(tools, paths, step, current, out)
        current = out
    if spec["size"]:
        out = folder / "cleaned.bc"
        addon._run(tools, (tools.llvm("opt"), "-passes=globaldce,verify", current, "-o", out), paths, f"{name}-cleanup")
        current = out
    obj = folder / "c.o"
    level = spec.get("llc", ("-O=2",))
    addon._run(tools, (tools.llvm("llc"), "-filetype=obj", *level, "-relocation-model=pic", *addon.CODEGEN_FLAGS, current, "-o", obj), paths, f"{name}-object")
    addon.run_checked(addon.link_argv(compile_argv, obj, folder / "libfx.node"), cwd=addon.REPO_ROOT, env=None,
                      timeout_s=900, log_path=paths.logs / f"{name}-link.json", require_empty_stderr=True)
    for item in folder.glob("*.bc"):
        item.unlink()
    return folder / "libfx.node"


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
    addon.emit_bitcode(tools, paths, compile_argv)
    addon.build_instrumented(tools, paths, compile_argv)
    addon.train(tools, paths)
    addons = {"control": paths.control}
    control_b = paths.root / "v" / "control-b" / "libfx.node"
    control_b.parent.mkdir(parents=True)
    shutil.copyfile(paths.control, control_b)
    addons["control-b"] = control_b
    sizes = {"control": paths.control.stat().st_size}
    for name, spec in VARIANTS.items():
        addons[name] = build_variant(tools, paths, compile_argv, name, spec)
        sizes[name] = addons[name].stat().st_size
    paths.home.mkdir(parents=True, exist_ok=True)
    measured = addon.measure_once(paths, addons, args.rounds, "diag")
    report = {"sizes": sizes, "pooled": {}, "median_round_ratios": {}}
    for name in addons:
        report["pooled"][name] = addon.summarize(measured[name])
        if name != "control":
            report["median_round_ratios"][name] = addon.median_round_ratios(measured["control"], measured[name])
    (paths.root / "diag.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"sizes": sizes, "median_round_ratios": report["median_round_ratios"]}, indent=1))


if __name__ == "__main__":
    main()
