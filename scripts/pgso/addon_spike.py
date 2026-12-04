#!/usr/bin/env python3
"""Measurement spike for a profile-guided libfx Node addon. Not for merge.

Builds today's ReleaseSafe addon (the control), the addon's LLVM module
before LLVM's passes, an instrumented addon, trains it on the native SDK
tests and the libfx benchmarks, and builds candidates from the profile with
the fx PGSO flags (scripts/pgso/pipeline.py). Each candidate is checked,
run through the native SDK lane, and timed against the control in
interleaved rounds.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import platform
import shlex
import shutil
import struct
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.pgso.pipeline import GENERATION_FLAGS, USE_FLAGS, verify_release_safe_ir  # noqa: E402

TARGETS = {
    "linux-x64": "x86_64-linux-gnu.2.34",
    "linux-arm64": "aarch64-linux-gnu.2.34",
    "darwin-x64": "x86_64-macos",
    "darwin-arm64": "aarch64-macos",
}
SCENARIOS = (
    ("napi-lane", ("node", "sdk/tests/test-node-napi.mjs"), {}),
    ("minimal-api", ("node", "sdk/tests/test-minimal-api.mjs"), {}),
    ("host-tools", ("node", "sdk/tests/test-host-tools.mjs", "native"), {}),
    ("hooks", ("node", "sdk/tests/test-hooks.mjs", "native"), {}),
    ("steering", ("node", "sdk/tests/test-agent-steering.mjs", "native"), {"LIBFX_TEST_HOOKS": "1"}),
    ("tool-cancel", ("node", "sdk/tests/test-host-tool-cancel.mjs", "native"), {}),
    ("mcp-stdio", ("node", "sdk/tests/test-mcp-adapter.mjs", "stdio", "native"), {}),
    ("skills-disk", ("node", "sdk/tests/test-skills-adapter.mjs", "disk", "native"), {}),
    ("bench-runtime", ("node", "benchmarks/libfx/bench-runtime.mjs", "--backend", "native", "--warm-samples", "100", "--stream-samples", "10"), {}),
    ("bench-capacity", ("node", "--expose-gc", "benchmarks/libfx/bench-capacity.mjs", "--backend", "native", "--count", "25"), {}),
)
TESTS_ONLY = tuple(name for name, _, _ in SCENARIOS if not name.startswith("bench-"))
INSTALLED = ROOT / "zig-out" / "lib" / "libfx.node"


def log(message: str) -> None:
    print(message, flush=True)


def run(argv, *, env=None, capture=False, check=True, timeout=5400, quiet=False):
    argv = [str(item) for item in argv]
    started = time.monotonic()
    result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=capture, text=True, timeout=timeout)
    if not quiet or result.returncode != 0:
        log(f"  [{time.monotonic() - started:7.1f}s exit {result.returncode}] {shlex.join(argv)[:240]}")
    if check and result.returncode != 0:
        if capture:
            log(result.stdout[-4000:])
            log(result.stderr[-4000:])
        raise SystemExit(f"command failed: {argv[0]}")
    return result


def sections(data: bytes) -> dict[str, int]:
    out: dict[str, int] = {}
    if data[:4] == b"\x7fELF":
        shoff = struct.unpack_from("<Q", data, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
        rows = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
        strings = rows[shstrndx][4]
        for row in rows:
            end = data.index(b"\0", strings + row[0])
            name = data[strings + row[0]:end].decode()
            if name:
                out[name] = row[5]
        return out
    ncmds = struct.unpack_from("<I", data, 16)[0]
    offset = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, offset)
        if cmd == 0x19:
            for index in range(struct.unpack_from("<I", data, offset + 64)[0]):
                at = offset + 72 + index * 80
                sect = data[at:at + 16].rstrip(b"\0").decode()
                seg = data[at + 16:at + 32].rstrip(b"\0").decode()
                out[f"{seg},{sect}"] = struct.unpack_from("<Q", data, at + 40)[0]
        offset += size
    return out


def frame_record_setups(data: bytes, arm64: bool) -> int:
    """The count sdk/tests/test-package-size.mjs checks (at least 1000)."""
    if arm64:
        return sum(1 for (word,) in struct.iter_unpack("<I", data[: len(data) - len(data) % 4]) if word & 0xFFC003FF == 0x910003FD)
    return data.count(b"\x55\x48\x89\xe5")


class Spike:
    def __init__(self, args):
        self.platform = args.platform
        self.target = TARGETS[args.platform]
        self.macos = "macos" in self.target
        self.arm64 = self.target.startswith("aarch64")
        self.out = pathlib.Path(args.out).resolve()
        self.llvm = pathlib.Path(args.llvm_bin).resolve()
        self.libllvm = self.llvm.parent / "lib" / ("libLLVM.dylib" if sys.platform == "darwin" else "libLLVM.so")
        self.zig_cache = self.out / "zc"
        # Darwin's continuous mode needs a page-aligned counter section, which Zig's linker does not give.
        self.raw_name = "%m-%p.profraw" if sys.platform == "darwin" else "%m-%p-%c.profraw"
        self.results: dict = {"platform": self.platform, "target": self.target, "host": platform.platform(), "variants": {}}

    def tool(self, name: str) -> pathlib.Path:
        return self.llvm / name

    def ir_size(self, command, source, output):
        return run((sys.executable, ROOT / "scripts/pgso/ir_size.py", "--libllvm", self.libllvm, command, source, output), capture=True)

    def profile_runtime(self) -> pathlib.Path:
        resource = pathlib.Path(run((self.tool("clang"), "--print-resource-dir"), capture=True, quiet=True).stdout.strip())
        if self.macos:
            return resource / "lib" / "darwin" / "libclang_rt.profile_osx.a"
        return resource / "lib" / f"{'aarch64' if self.arm64 else 'x86_64'}-unknown-linux-gnu" / "libclang_rt.profile.a"

    def link(self, obj: pathlib.Path, dest: pathlib.Path, inputs=(), flags=()):
        """Link `obj` the way Zig links the control: the same linker, flags, libc, and compiler runtime."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        argv = [
            "zig", "build-lib", "-dynamic", "-fstrip", "-fno-stack-check", "-fno-stack-protector",
            "-fno-omit-frame-pointer", "-fno-error-tracing", "-fno-unwind-tables", "-OReleaseSafe",
            "-target", self.target, "-mcpu", "baseline", "-lc", "-fallow-shlib-undefined", "--name", "libfx",
        ]
        if self.macos:
            argv += ["-install_name", "@rpath/liblibfx.dylib"]
        argv += [*flags, obj, *inputs, f"-femit-bin={dest}", "--cache-dir", self.zig_cache]
        run(argv, capture=True)

    def control(self):
        log("== control and bitcode")
        result = run(
            ("zig", "build", "libfx-napi", "-Dnapi-surface=core", f"-Dtarget={self.target}", "-Dcpu=baseline",
             "--prefix", self.out / "control-prefix", "--cache-dir", self.zig_cache, "--verbose"),
            capture=True,
        )
        lines = [
            line.split("info(verbose): ", 1)[1]
            for line in (result.stdout + result.stderr).splitlines()
            if "info(verbose): " in line and " build-lib " in line and "napi_core_main" in line
        ]
        if len(lines) != 1:
            raise SystemExit(f"expected one addon compile, found {len(lines)}")
        (self.out / "control").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.out / "control-prefix/lib/libfx.node", self.out / "control/libfx.node")
        compile_argv = [item for item in shlex.split(lines[0]) if item != "--listen=-"]
        run((*compile_argv, "-fno-emit-bin", f"--verbose-llvm-bc={self.out / 'addon.bc'}"), capture=True)
        if (self.out / "addon.bc").read_bytes()[:4] != b"BC\xc0\xde":
            raise SystemExit("Zig did not write the addon bitcode")
        self.ir_size("outline-helpers", self.out / "addon.bc", self.out / "addon.oh.bc")
        (self.out / "addon.bc").unlink()
        # Control relinked from Zig's own object would be the strongest link
        # check; instead the candidate checks below compare its exports and
        # load commands with the control's.

    def instrument(self):
        log("== instrumented addon")
        raw = self.out / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        run((self.tool("opt"), *GENERATION_FLAGS, f"-profile-file={raw / ('default-' + self.raw_name)}",
             self.out / "addon.oh.bc", "-o", self.out / "instr.bc"), capture=True)
        run((self.tool("llc"), "-filetype=obj", "-O=2", "-relocation-model=pic", self.out / "instr.bc", "-o", self.out / "instr.o"), capture=True)
        (self.out / "instr.bc").unlink()
        flags = () if self.macos else ("--force_undefined", "__llvm_profile_runtime")
        self.link(self.out / "instr.o", self.out / "instr/libfx.node", inputs=(self.profile_runtime(),), flags=flags)
        names = sections((self.out / "instr/libfx.node").read_bytes())
        if not any("__llvm_prf_cnts" in name for name in names):
            raise SystemExit("instrumented addon has no profile counters")

    def train(self):
        log("== training")
        raw = self.out / "raw"
        INSTALLED.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.out / "instr/libfx.node", INSTALLED)
        training = {}
        for name, argv, extra in SCENARIOS:
            folder = raw / name
            folder.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "FX_SOUND": "0", "LLVM_PROFILE_FILE": str(folder / self.raw_name), **extra}
            started = time.monotonic()
            result = run(argv, env=env, capture=True, check=False)
            count = len(list(folder.glob("*.profraw")))
            training[name] = {"exit": result.returncode, "seconds": round(time.monotonic() - started, 1), "profiles": count}
            log(f"  TRAIN {name}: exit {result.returncode}, {count} profiles")
            if result.returncode != 0 or count == 0:
                log(result.stderr[-3000:])
                raise SystemExit(f"training scenario failed: {name}")
        INSTALLED.unlink()
        self.results["training"] = training
        strays = sorted(raw.glob("*.profraw"))
        for label, names in (("native", [n for n, _, _ in SCENARIOS]), ("tests", TESTS_ONLY)):
            files = [path for name in names for path in sorted((raw / name).glob("*.profraw"))] + strays
            run((self.tool("llvm-profdata"), "merge", "--failure-mode=all", "-o", self.out / f"{label}.profdata", *files), capture=True)

    def profile_use(self, profile: pathlib.Path, label: str) -> pathlib.Path:
        output = self.out / f"pu-{label}.bc"
        if not output.exists():
            result = run((self.tool("opt"), *USE_FLAGS, f"-profile-file={profile}", self.out / "addon.oh.bc", "-o", output), capture=True)
            mismatches = result.stderr.count("hash mismatch")
            self.results.setdefault("profile_use", {})[label] = {"hash_mismatches": mismatches, "stderr_lines": len(result.stderr.splitlines())}
            log(f"  profile {label}: {mismatches} hash mismatches")
        return output

    def size_passes(self, source: pathlib.Path, output: pathlib.Path, cold_memops: bool):
        steps = ["sparse-constants", "overlay-constants", "compact-error-names"] + (["cold-memops"] if cold_memops else [])
        current = source
        for index, step in enumerate(steps):
            nxt = output.with_name(f"{output.name}.{index}.bc")
            summary = self.ir_size(step, current, nxt).stdout.strip()
            log(f"    {step}: {summary[:160]}")
            if current != source:
                current.unlink()
            current = nxt
        run((self.tool("opt"), "-passes=globaldce,verify", current, "-o", output), capture=True)
        current.unlink()

    def build_variant(self, name: str, profile: pathlib.Path, label: str, *, size=False, cold_memops=False, llc_flags=()):
        log(f"== variant {name}")
        folder = self.out / "v" / name
        folder.mkdir(parents=True, exist_ok=True)
        base = self.profile_use(profile, label)
        final = base
        if size:
            final = folder / "size.bc"
            self.size_passes(base, final, cold_memops)
        ir = folder / "final.ll"
        run((self.tool("llvm-dis"), final, "-o", ir), capture=True)
        verify_release_safe_ir(ir)
        ir.unlink()
        run((self.tool("llc"), "-filetype=obj", "-O=2", "-relocation-model=pic", *llc_flags, final, "-o", folder / "c.o"), capture=True)
        if final != base:
            final.unlink()
        self.link(folder / "c.o", folder / "libfx.node")
        (folder / "c.o").unlink()

    def exports(self, path: pathlib.Path) -> list[str]:
        flags = ("--extern-only", "--defined-only") if self.macos else ("-D", "--defined-only")
        out = run((self.tool("llvm-nm"), *flags, path), capture=True, quiet=True).stdout
        return sorted(line.split()[-1] for line in out.splitlines() if line.strip())

    def load_commands(self, path: pathlib.Path) -> str:
        if not self.macos:
            return run((self.tool("llvm-readelf"), "--dynamic", "--program-headers", "--wide", path), capture=True, quiet=True).stdout
        text = run(("otool", "-l", path), capture=True, quiet=True).stdout
        keep = []
        for block in text.split("Load command")[1:]:
            if any(kind in block for kind in ("LC_BUILD_VERSION", "LC_ID_DYLIB", "LC_LOAD_DYLIB", "LC_CODE_SIGNATURE")):
                keep.append(" ".join(line.strip() for line in block.splitlines() if line.strip() and "offset" not in line and "size" not in line and "dataoff" not in line and "datasize" not in line))
        return "\n".join(keep)

    def check(self, name: str, path: pathlib.Path):
        data = path.read_bytes()
        names = sections(data)
        text = names.get(".text", names.get("__TEXT,__text", 0))
        row = {
            "file": len(data),
            "gzip9": len(gzip.compress(data, 9)),
            "text": text,
            "frame_records": frame_record_setups(data, self.arm64),
            "unwind_sections": sorted(n for n in names if n.endswith(("eh_frame", "__unwind_info"))),
            "profile_sections": sorted(n for n in names if "__llvm_prf" in n),
            "exports_match": self.exports(path) == self.exports(self.out / "control/libfx.node"),
        }
        if not self.macos:
            row["load_commands_match"] = None
        else:
            row["load_commands_match"] = self.load_commands(path) == self.load_commands(self.out / "control/libfx.node")
            row["codesign"] = run(("codesign", "--verify", "--strict", path), capture=True, check=False, quiet=True).returncode == 0
        self.results["variants"].setdefault(name, {}).update(row)
        log(f"  CHECK {name}: {json.dumps(row)}")

    def behavior(self, name: str, path: pathlib.Path):
        shutil.copyfile(path, INSTALLED)
        started = time.monotonic()
        result = run(("node", "sdk/tests/test-node-napi.mjs"), env={**os.environ, "FX_SOUND": "0"}, capture=True, check=False, timeout=1200)
        INSTALLED.unlink()
        passed = result.returncode == 0
        self.results["variants"][name]["napi_lane"] = {"passed": passed, "seconds": round(time.monotonic() - started, 1)}
        log(f"  BEHAVIOR {name}: {'pass' if passed else 'FAIL'}")
        if not passed:
            log(result.stdout[-3000:])
            log(result.stderr[-3000:])

    def measure(self, names: list[str], rounds: int):
        log("== measurement")
        samples = {name: {} for name in names}
        for round_index in range(rounds):
            for offset in range(len(names)):
                name = names[(offset + round_index) % len(names)]
                path = self.out / ("control" if name == "control" else f"v/{name}") / "libfx.node"
                shutil.copyfile(path, INSTALLED)
                env = {**os.environ, "FX_SOUND": "0"}
                runtime = run(("node", "benchmarks/libfx/bench-runtime.mjs", "--backend", "native", "--warm-samples", "200", "--stream-samples", "30"), env=env, capture=True, quiet=True)
                report = json.loads(runtime.stdout)
                bucket = samples[name]
                for row in report["warm_samples"]:
                    bucket.setdefault("warm_first_text_ms", []).append(row["first_text_at"] - row["prompt_at"])
                    bucket.setdefault("warm_completion_ms", []).append(row["completed_at"] - row["prompt_at"])
                for stream in report["streams"]:
                    label = "stream_small_1x1_ms" if stream["chunks"] == 1 else ("stream_small_1000x1_ms" if stream["bytes"] == 1 else f"stream_bulk_{stream['chunks']}x{stream['bytes']}_ms")
                    bucket.setdefault(label, []).extend(row["completion_ms"] for row in stream["rows"])
                started = time.monotonic()
                capacity = run(("node", "--expose-gc", "benchmarks/libfx/bench-capacity.mjs", "--backend", "native", "--count", "25"), env=env, capture=True, quiet=True)
                bucket.setdefault("capacity_run_ms", []).append((time.monotonic() - started) * 1000)
                cap = json.loads(capacity.stdout)
                if cap["failures"]:
                    raise SystemExit(f"capacity failures for {name}: {cap['failures']}")
                bucket.setdefault("capacity_prompted_rss_mib", []).append(next(s["rss_bytes"] for s in cap["snapshots"] if s["stage"] == "prompted") / 1048576)
            log(f"  round {round_index + 1}/{rounds}")
        INSTALLED.unlink()

        def pct(values, fraction):
            values = sorted(values)
            k = (len(values) - 1) * fraction
            low = int(k)
            high = min(low + 1, len(values) - 1)
            return values[low] + (values[high] - values[low]) * (k - low)

        for name, bucket in samples.items():
            self.results["variants"].setdefault(name, {})["speed"] = {
                metric: {"n": len(values), "p50": round(pct(values, 0.5), 4), "p95": round(pct(values, 0.95), 4)}
                for metric, values in bucket.items()
            }
        (self.out / "samples.json").write_text(json.dumps(samples))

    def report(self):
        variants = self.results["variants"]
        control = variants["control"]
        lines = [f"## {self.platform} ({self.target}) on {self.results['host']}", ""]
        lines.append("| variant | file | gzip -9 | .text | frame records | exports | lane |")
        lines.append("|---|---:|---:|---:|---:|---|---|")
        for name, row in variants.items():
            if "file" not in row:
                continue
            delta = lambda key: f"{row[key]:,} ({(row[key] / control[key] - 1) * 100:+.1f}%)" if name != "control" else f"{row[key]:,}"
            lane = row.get("napi_lane", {}).get("passed")
            lines.append(f"| {name} | {delta('file')} | {delta('gzip9')} | {delta('text')} | {row['frame_records']} | {'same' if row['exports_match'] else 'DIFF'} | {'pass' if lane else ('FAIL' if lane is False else '-')} |")
        lines += ["", "| metric | " + " | ".join(n for n in variants if "speed" in variants[n]) + " |", "|---|" + "---:|" * sum(1 for n in variants if "speed" in variants[n])]
        for metric in control.get("speed", {}):
            cells = []
            for name, row in variants.items():
                if "speed" not in row:
                    continue
                s, b = row["speed"][metric], control["speed"][metric]
                cell = f"{s['p50']:.2f} / {s['p95']:.2f}"
                if name != "control":
                    cell += f" ({(s['p50'] / b['p50'] - 1) * 100:+.0f}% / {(s['p95'] / b['p95'] - 1) * 100:+.0f}%)"
                cells.append(cell)
            lines.append(f"| {metric} p50 / p95 | " + " | ".join(cells) + " |")
        text = "\n".join(lines) + "\n"
        log(text)
        (self.out / "results.json").write_text(json.dumps(self.results, indent=2))
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as stream:
                stream.write(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=sorted(TARGETS), required=True)
    parser.add_argument("--llvm-bin", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cross-profile")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    spike = Spike(args)
    if spike.out.exists():
        shutil.rmtree(spike.out)
    spike.out.mkdir(parents=True)
    spike.control()
    spike.instrument()
    spike.train()
    if args.train_only:
        return
    native = spike.out / "native.profdata"
    never = ("-enable-machine-outliner=never",)
    if spike.arm64:
        # LLVM's default code generation, which outlines the size-compiled AArch64 code.
        spike.build_variant("pu", native, "native")
    spike.build_variant("pu-nomo", native, "native", llc_flags=never)
    spike.build_variant("pu-nomo-size", native, "native", size=True, cold_memops=True, llc_flags=never)
    spike.build_variant("pu-nomo-size-nocm", native, "native", size=True, llc_flags=never)
    spike.build_variant("pu-nomo-tests", spike.out / "tests.profdata", "tests", llc_flags=never)
    (spike.out / "v/control-b").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(spike.out / "control/libfx.node", spike.out / "v/control-b/libfx.node")
    names = ["control", "control-b"] + [p.name for p in sorted((spike.out / "v").iterdir()) if p.name != "control-b"]
    spike.check("control", spike.out / "control/libfx.node")
    for name in names[1:]:
        spike.check(name, spike.out / "v" / name / "libfx.node")
        if name != "control-b":
            spike.behavior(name, spike.out / "v" / name / "libfx.node")
    spike.measure(names, args.rounds)
    spike.report()


if __name__ == "__main__":
    main()
