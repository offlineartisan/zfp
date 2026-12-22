#!/usr/bin/env python3
"""
H5Z-ZFP Downstream Benchmark Harness (Gates R, P, and M).

Runs unmodified LLNL/H5Z-ZFP (libh5zzfp.so) and unmodified system /usr/bin/h5repack
(HDF5 2.3.0), swapping ONLY libzfp.so.1 via LD_LIBRARY_PATH:
  - stock:        unmodified zfp 1.0.1 CMake Release (-O3 -DNDEBUG, word8 as required by H5Z-ZFP)
  - stock-word64: unmodified zfp 1.0.1 CMake Release (-O3 -DNDEBUG, default word64 for Gate R reference)
  - rattle:       proved 0-axiom Rattle opt kernels (libzfp_rattle.so) + stock fallback
  - backport:     pure-Rust Bucket-A backport staticlib (zfp_gedk::dsp_opt, zero Rattle dep) + stock fallback
  - profile:      stock + nanosecond kernel timer for Gate P Amdahl fraction f

Uses persistent process-isolated C workers pinned to CPU 0 (taskset -c 0),
seeded-shuffled interleaved round order, bootstrap 95% CIs (10,000 resamples),
and Linux user-space perf_event_open hardware PMU counters (cycles + instructions).
"""

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
WORK_DIR = DEMO_DIR / "work"
WORKER_BIN = WORK_DIR / "bench_worker"
PLUGIN_DIR = WORK_DIR / "install-h5z-zfp" / "plugin"
PLUGIN_SO = PLUGIN_DIR / "libh5zzfp.so"
H5REPACK_BIN = Path(shutil.which("h5repack") or "/usr/bin/h5repack")

WORKLOADS = [
    {
        "id": "d2_f32_prec16",
        "desc": "2D f32 1800x3600 (CESM-ATM grid), prec=16",
        "dims": 2,
        "dtype": "f32",
        "shape": [1800, 3600],
        "chunk": [256, 256],
        "mode": "prec=16",
        "raw_bytes": 1800 * 3600 * 4,
        "h5repack_filter": "UD=32013,0,3,2,0,16",
        "control": False,
    },
    {
        "id": "d2_f32_rate8",
        "desc": "2D f32 1800x3600 (CESM-ATM grid), rate=8",
        "dims": 2,
        "dtype": "f32",
        "shape": [1800, 3600],
        "chunk": [256, 256],
        "mode": "rate=8",
        "raw_bytes": 1800 * 3600 * 4,
        "h5repack_filter": "UD=32013,0,4,1,0,0,1075838976",
        "control": False,
    },
    {
        "id": "d2_f64_acc1e4",
        "desc": "2D f64 1024x2048, acc=1e-4",
        "dims": 2,
        "dtype": "f64",
        "shape": [1024, 2048],
        "chunk": [256, 256],
        "mode": "acc=1e-4",
        "raw_bytes": 1024 * 2048 * 8,
        "h5repack_filter": "UD=32013,0,4,3,0,3944497965,1058682594",
        "control": False,
    },
    {
        "id": "d2_f32_rev",
        "desc": "2D f32 1024x2048, reversible (lossless)",
        "dims": 2,
        "dtype": "f32",
        "shape": [1024, 2048],
        "chunk": [256, 256],
        "mode": "reversible",
        "raw_bytes": 1024 * 2048 * 4,
        "h5repack_filter": "UD=32013,0,1,5",
        "control": False,
    },
    {
        "id": "d1_f32_rate8",
        "desc": "1D f32 4,194,304 stream, rate=8",
        "dims": 1,
        "dtype": "f32",
        "shape": [4194304],
        "chunk": [65536],
        "mode": "rate=8",
        "raw_bytes": 4194304 * 4,
        "h5repack_filter": "UD=32013,0,4,1,0,0,1075838976",
        "control": False,
    },
    {
        "id": "d3_f32_prec16",
        "desc": "3D f32 64x128x128, prec=16 (untouched 3D control)",
        "dims": 3,
        "dtype": "f32",
        "shape": [64, 128, 128],
        "chunk": [32, 32, 32],
        "mode": "prec=16",
        "raw_bytes": 64 * 128 * 128 * 4,
        "h5repack_filter": "UD=32013,0,3,2,0,16",
        "control": True,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def diff_files_bytes(p1: Path, p2: Path) -> tuple[int, int, int]:
    b1 = p1.read_bytes()
    b2 = p2.read_bytes()
    n = min(len(b1), len(b2))
    diffs = sum(1 for i in range(n) if b1[i] != b2[i]) + abs(len(b1) - len(b2))
    return diffs, len(b1), len(b2)


def bootstrap_ratio_ci(base_samples, target_samples, n_boot=10000, seed=20261221):
    rng = random.Random(seed)
    nb = len(base_samples)
    nt = len(target_samples)
    ratios = []
    for _ in range(n_boot):
        mb = statistics.median(base_samples[rng.randrange(nb)] for _ in range(nb))
        mt = statistics.median(target_samples[rng.randrange(nt)] for _ in range(nt))
        ratios.append(mb / mt if mt > 0 else 0.0)
    ratios.sort()
    lo = ratios[int(0.025 * n_boot)]
    hi = ratios[int(0.975 * n_boot)]
    point = statistics.median(base_samples) / statistics.median(target_samples)
    return round(point, 4), [round(lo, 4), round(hi, 4)]


class PersistentWorker:
    def __init__(self, arm: str, lib_dir: Path, cpu_pin: str = "0"):
        self.arm = arm
        self.lib_dir = lib_dir
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{PLUGIN_DIR}"
        env["HDF5_PLUGIN_PATH"] = str(PLUGIN_DIR)
        cmd = ["taskset", "-c", cpu_pin, str(WORKER_BIN)]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            bufsize=1,
        )
        self.info = self.call("info")
        self._verify_isolation()

    def _verify_isolation(self):
        expected_variant = {
            "stock": "stock",
            "stock-word64": "stock",
            "rattle": "rattle-opt",
            "rattle-word64": "rattle-opt",
            "backport": "rust-backport",
            "backport-word64": "rust-backport",
            "profile": "stock-profile",
        }[self.arm]
        if self.info["variant"] != expected_variant:
            raise RuntimeError(f"Arm {self.arm}: expected variant {expected_variant}, got {self.info}")
        maps = self.info["maps"]
        if not any(str(self.lib_dir) in m and "libzfp.so" in m for m in maps):
            raise RuntimeError(f"Arm {self.arm}: expected libzfp from {self.lib_dir}, maps={maps}")

    def call(self, line: str) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        out = self.proc.stdout.readline()
        if not out:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Worker {self.arm} died on '{line}': {err}")
        data = json.loads(out)
        if "error" in data:
            raise RuntimeError(f"Worker {self.arm} error on '{line}': {data}")
        return data

    def close(self):
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.wait(timeout=5)


def run_h5repack(arm_lib_dir: Path, args: list[str], cpu_pin: str = "0", profile_out: Path | None = None) -> tuple[int, int]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{arm_lib_dir}:{PLUGIN_DIR}"
    env["HDF5_PLUGIN_PATH"] = str(PLUGIN_DIR)
    if profile_out is not None:
        env["ZFP_PROFILE_OUT"] = str(profile_out)
    else:
        env.pop("ZFP_PROFILE_OUT", None)
    cmd = ["taskset", "-c", cpu_pin, str(H5REPACK_BIN)] + args
    t0 = time.perf_counter_ns()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    t1 = time.perf_counter_ns()
    if res.returncode != 0:
        raise RuntimeError(f"h5repack failed ({res.returncode}): {res.stderr}\ncmd={cmd}")
    return t1 - t0, res.returncode


def get_host_info() -> dict:
    cpu_model = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    governor = "unknown"
    try:
        governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except Exception:
        pass
    gcc_ver = subprocess.check_output(["cc", "--version"], text=True).splitlines()[0]
    h5repack_ver = subprocess.check_output([str(H5REPACK_BIN), "--version"], text=True).strip()
    return {
        "cpu_model": cpu_model,
        "governor": governor,
        "kernel": platform.release(),
        "compiler": gcc_ver,
        "h5repack_version": h5repack_ver,
        "h5repack_path": str(H5REPACK_BIN),
        "h5repack_sha256": sha256_file(H5REPACK_BIN),
        "libh5zzfp_path": str(PLUGIN_SO),
        "libh5zzfp_sha256": sha256_file(PLUGIN_SO),
    }


def summarize_times(ns_list: list[int], raw_bytes: int, cycles_list=None, insts_list=None) -> dict:
    med_ns = statistics.median(ns_list)
    med_ms = med_ns / 1e6
    mb_s = (raw_bytes / 1e6) / (med_ns / 1e9) if med_ns > 0 else 0.0
    out = {
        "median_ms": round(med_ms, 4),
        "min_ms": round(min(ns_list) / 1e6, 4),
        "max_ms": round(max(ns_list) / 1e6, 4),
        "throughput_mb_s": round(mb_s, 2),
        "samples_ms": [round(x / 1e6, 4) for x in ns_list],
    }
    if cycles_list and any(c > 0 for c in cycles_list):
        mc = statistics.median(cycles_list)
        mi = statistics.median(insts_list)
        out["median_cycles"] = int(mc)
        out["median_instructions"] = int(mi)
        out["ipc"] = round(mi / mc, 3) if mc > 0 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--cpu", type=str, default="0")
    ap.add_argument("--out", type=Path, default=DEMO_DIR / "results.json")
    args = ap.parse_args()

    arm_dirs = {
        "stock": WORK_DIR / "install-stock" / "lib",
        "rattle": WORK_DIR / "install-rattle" / "lib",
        "backport": WORK_DIR / "install-backport" / "lib",
        "profile": WORK_DIR / "install-profile" / "lib",
        "stock-word64": WORK_DIR / "install-stock-word64" / "lib",
        "rattle-word64": WORK_DIR / "install-rattle-word64" / "lib",
        "backport-word64": WORK_DIR / "install-backport-word64" / "lib",
    }

    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    tmp_dir = Path(tempfile.mkdtemp(prefix="zfp_h5_bench_", dir=str(shm_root)))
    print(f"Temp benchmark directory (RAM-backed): {tmp_dir}")

    workers = {}
    try:
        host = get_host_info()
        print(f"Host: {host['cpu_model']} (gov={host['governor']}, {host['h5repack_version']})")
        print(f"Plugin: {PLUGIN_SO} (sha256={host['libh5zzfp_sha256'][:12]}...)")

        # Start persistent workers for main arms
        for arm in ["stock", "rattle", "backport", "profile", "stock-word64", "rattle-word64", "backport-word64"]:
            workers[arm] = PersistentWorker(arm, arm_dirs[arm], cpu_pin=args.cpu)
            print(f"  Worker {arm:15s}: variant={workers[arm].info['variant']:13s} word_bits={workers[arm].info['word_bits']} perf={workers[arm].info['has_perf']}")

        # ------------------------------------------------------------------
        # 1. Parity checks (0 diff bytes)
        # ------------------------------------------------------------------
        print("\n=== Step 1: Exact Parity Checks (Gate R word64 + Gate M H5Z-ZFP + h5repack) ===")
        parity_results = {}
        raw_h5_paths = {}
        stock_comp_h5_paths = {}

        for w in WORKLOADS:
            wid = w["id"]
            # 1a. Gate R word64: exact 0 diff bytes on BOTH compressed bitstream AND decompressed array
            c64 = {}
            d64 = {}
            for arm in ["stock-word64", "rattle-word64", "backport-word64"]:
                cp = tmp_dir / f"{wid}_{arm}.zfp"
                dp = tmp_dir / f"{wid}_{arm}.dec"
                workers[arm].call(f"dump_gate_r {wid} {cp} {dp}")
                c64[arm] = cp
                d64[arm] = dp

            w64_comp_rattle, len_s64, len_r64 = diff_files_bytes(c64["stock-word64"], c64["rattle-word64"])
            w64_comp_back, _, len_b64 = diff_files_bytes(c64["stock-word64"], c64["backport-word64"])
            w64_dec_rattle, _, _ = diff_files_bytes(d64["stock-word64"], d64["rattle-word64"])
            w64_dec_back, _, _ = diff_files_bytes(d64["stock-word64"], d64["backport-word64"])

            if any(x != 0 for x in [w64_comp_rattle, w64_comp_back, w64_dec_rattle, w64_dec_back]):
                raise RuntimeError(
                    f"Gate R word64 parity FAILED on {wid}: comp=({w64_comp_rattle},{w64_comp_back}) "
                    f"dec=({w64_dec_rattle},{w64_dec_back})"
                )

            # 1b. Gate M HDF5 (H5Z-ZFP dynamic plugin, word8)
            raw_h5 = tmp_dir / f"{wid}_raw.h5"
            workers["stock"].call(f"create_raw_h5 {wid} {raw_h5}")
            raw_h5_paths[wid] = raw_h5

            h5_files = {}
            h5_dec_bins = {}
            for arm in ["stock", "rattle", "backport"]:
                hf = tmp_dir / f"{wid}_h5_{arm}.h5"
                r = workers[arm].call(f"gate_m_hdf5 {wid} write {hf}")
                if r["status"] != 0:
                    raise RuntimeError(f"H5Dwrite failed for {wid}/{arm}: {r}")
                h5_files[arm] = hf
                db = tmp_dir / f"{wid}_h5_dec_{arm}.bin"
                workers[arm].call(f"dump_h5_dataset {wid} {hf} {db}")
                h5_dec_bins[arm] = db

            # Cross-read check: stock (word8) decompresses rattle & backport HDF5 files
            cross_rattle_bin = tmp_dir / f"{wid}_cross_stock_reads_rattle.bin"
            cross_back_bin = tmp_dir / f"{wid}_cross_stock_reads_back.bin"
            workers["stock"].call(f"dump_h5_dataset {wid} {h5_files['rattle']} {cross_rattle_bin}")
            workers["stock"].call(f"dump_h5_dataset {wid} {h5_files['backport']} {cross_back_bin}")

            h5_dec_diff_rattle, _, _ = diff_files_bytes(h5_dec_bins["stock"], h5_dec_bins["rattle"])
            h5_dec_diff_back, _, _ = diff_files_bytes(h5_dec_bins["stock"], h5_dec_bins["backport"])
            h5_cross_diff_rattle, _, _ = diff_files_bytes(h5_dec_bins["stock"], cross_rattle_bin)
            h5_cross_diff_back, _, _ = diff_files_bytes(h5_dec_bins["stock"], cross_back_bin)

            if any(x != 0 for x in [h5_dec_diff_rattle, h5_dec_diff_back, h5_cross_diff_rattle, h5_cross_diff_back]):
                raise RuntimeError(
                    f"H5Z-ZFP HDF5 parity FAILED on {wid}: "
                    f"dec=({h5_dec_diff_rattle},{h5_dec_diff_back}) cross=({h5_cross_diff_rattle},{h5_cross_diff_back})"
                )

            stock_comp_h5_paths[wid] = h5_files["stock"]

            # 1c. h5repack CLI round-trip parity
            repack_dec_bins = {}
            repack_comp_sizes = {}
            for arm in ["stock", "rattle", "backport"]:
                out_c = tmp_dir / f"{wid}_repack_c_{arm}.h5"
                out_d = tmp_dir / f"{wid}_repack_d_{arm}.h5"
                run_h5repack(arm_dirs[arm], ["-f", f"field:{w['h5repack_filter']}", str(raw_h5), str(out_c)], cpu_pin=args.cpu)
                run_h5repack(arm_dirs[arm], ["-f", "field:NONE", str(out_c), str(out_d)], cpu_pin=args.cpu)
                repack_comp_sizes[arm] = out_c.stat().st_size
                rdb = tmp_dir / f"{wid}_repack_dec_{arm}.bin"
                workers["stock"].call(f"dump_h5_dataset {wid} {out_d} {rdb}")
                repack_dec_bins[arm] = rdb

            rep_diff_rattle, _, _ = diff_files_bytes(repack_dec_bins["stock"], repack_dec_bins["rattle"])
            rep_diff_back, _, _ = diff_files_bytes(repack_dec_bins["stock"], repack_dec_bins["backport"])
            if rep_diff_rattle != 0 or rep_diff_back != 0:
                raise RuntimeError(f"h5repack parity FAILED on {wid}: ({rep_diff_rattle}, {rep_diff_back})")

            # Reversible lossless check against original raw HDF5 dataset
            rev_orig_diff = None
            if w["mode"] == "reversible":
                orig_bin = tmp_dir / f"{wid}_orig_raw.bin"
                workers["stock"].call(f"dump_h5_dataset {wid} {raw_h5} {orig_bin}")
                d_r, _, _ = diff_files_bytes(orig_bin, h5_dec_bins["rattle"])
                d_b, _, _ = diff_files_bytes(orig_bin, h5_dec_bins["backport"])
                if d_r != 0 or d_b != 0:
                    raise RuntimeError(f"Reversible lossless check FAILED on {wid}: ({d_r}, {d_b})")
                rev_orig_diff = 0

            comp_ratio = round(w["raw_bytes"] / h5_files["stock"].stat().st_size, 2)
            parity_results[wid] = {
                "word64_compressed_diff_bytes": {"rattle": w64_comp_rattle, "backport": w64_comp_back},
                "word64_decompressed_diff_bytes": {"rattle": w64_dec_rattle, "backport": w64_dec_back},
                "h5z_decompressed_diff_bytes": {"rattle": h5_dec_diff_rattle, "backport": h5_dec_diff_back},
                "h5z_cross_read_by_stock_diff_bytes": {"rattle": h5_cross_diff_rattle, "backport": h5_cross_diff_back},
                "h5repack_roundtrip_diff_bytes": {"rattle": rep_diff_rattle, "backport": rep_diff_back},
                "reversible_vs_original_diff_bytes": rev_orig_diff,
                "h5_file_bytes": {
                    "raw": raw_h5.stat().st_size,
                    "stock": h5_files["stock"].stat().st_size,
                    "rattle": h5_files["rattle"].stat().st_size,
                    "backport": h5_files["backport"].stat().st_size,
                },
                "compression_ratio": comp_ratio,
            }
            print(f"  {wid:15s}: 0 diff bytes (word64 comp+dec, H5Z-ZFP, cross-read, h5repack) | ratio={comp_ratio:.2f}x")

        # Close word64 rattle/backport workers (keep stock-word64 for Gate R comparison)
        workers["rattle-word64"].close()
        workers["backport-word64"].close()
        del workers["rattle-word64"]
        del workers["backport-word64"]

        # ------------------------------------------------------------------
        # 2. Gate R: Direct zfp_compress / zfp_decompress (word8 + word64)
        # ------------------------------------------------------------------
        print(f"\n=== Step 2: Gate R (Direct C ABI zfp_compress / zfp_decompress, {args.rounds} interleaved rounds) ===")
        rng = random.Random(args.seed)
        gate_r_arms = ["stock", "stock-word64", "rattle", "backport"]
        gate_r_results = {}

        for w in WORKLOADS:
            wid = w["id"]
            gate_r_results[wid] = {}
            for op in ["compress", "decompress"]:
                # Warmup
                for arm in gate_r_arms:
                    workers[arm].call(f"gate_r {wid} {op}")

                times = {arm: [] for arm in gate_r_arms}
                cycles = {arm: [] for arm in gate_r_arms}
                insts = {arm: [] for arm in gate_r_arms}

                for _ in range(args.rounds):
                    order = list(gate_r_arms)
                    rng.shuffle(order)
                    for arm in order:
                        r = workers[arm].call(f"gate_r {wid} {op}")
                        times[arm].append(r["elapsed_ns"])
                        cycles[arm].append(r["cycles"])
                        insts[arm].append(r["instructions"])

                entry = {
                    arm: summarize_times(times[arm], w["raw_bytes"], cycles[arm], insts[arm])
                    for arm in gate_r_arms
                }
                entry["speedup_vs_stock_word8"] = {}
                entry["speedup_vs_stock_word64"] = {}
                for target in ["rattle", "backport"]:
                    sp8, ci8 = bootstrap_ratio_ci(times["stock"], times[target], seed=args.seed)
                    sp64, ci64 = bootstrap_ratio_ci(times["stock-word64"], times[target], seed=args.seed)
                    entry["speedup_vs_stock_word8"][target] = {"median": sp8, "ci95": ci8}
                    entry["speedup_vs_stock_word64"][target] = {"median": sp64, "ci95": ci64}

                gate_r_results[wid][op] = entry
                print(
                    f"  {wid:15s} {op:10s}: stock(w8)={entry['stock']['median_ms']:6.2f}ms "
                    f"stock(w64)={entry['stock-word64']['median_ms']:6.2f}ms | "
                    f"rattle={entry['rattle']['median_ms']:6.2f}ms ({entry['speedup_vs_stock_word8']['rattle']['median']:.2f}x w8 / {entry['speedup_vs_stock_word64']['rattle']['median']:.2f}x w64) | "
                    f"backport={entry['backport']['median_ms']:6.2f}ms ({entry['speedup_vs_stock_word8']['backport']['median']:.2f}x w8 / {entry['speedup_vs_stock_word64']['backport']['median']:.2f}x w64)"
                )

        # ------------------------------------------------------------------
        # 3. Gate P: Profiled kernel share f + Amdahl prediction
        # ------------------------------------------------------------------
        print("\n=== Step 3: Gate P (Profiled kernel share f & Amdahl prediction) ===")
        gate_p_results = {"hdf5_api": {}, "h5repack": {}}

        for w in WORKLOADS:
            wid = w["id"]
            gate_p_results["hdf5_api"][wid] = {}
            gate_p_results["h5repack"][wid] = {}

            # 3a. HDF5 C API write & read
            for op, zop in [("write", "compress"), ("read", "decompress")]:
                shares = []
                calls_list = []
                for _ in range(3):
                    hf = tmp_dir / f"{wid}_prof_{op}.h5" if op == "write" else stock_comp_h5_paths[wid]
                    r = workers["profile"].call(f"gate_m_hdf5 {wid} {op} {hf}")
                    k_ns = r["prof_compress_ns"] if op == "write" else r["prof_decompress_ns"]
                    k_calls = r["prof_compress_calls"] if op == "write" else r["prof_decompress_calls"]
                    f_share = min(1.0, k_ns / r["elapsed_ns"]) if r["elapsed_ns"] > 0 else 0.0
                    shares.append(f_share)
                    calls_list.append(k_calls)
                f_med = statistics.median(shares)
                s_rat = gate_r_results[wid][zop]["speedup_vs_stock_word8"]["rattle"]["median"]
                s_bp = gate_r_results[wid][zop]["speedup_vs_stock_word8"]["backport"]["median"]
                pred_rat = 1.0 / ((1.0 - f_med) + f_med / s_rat) if s_rat > 0 else 1.0
                pred_bp = 1.0 / ((1.0 - f_med) + f_med / s_bp) if s_bp > 0 else 1.0
                gate_p_results["hdf5_api"][wid][op] = {
                    "kernel_share_f": round(f_med, 4),
                    "kernel_calls": int(statistics.median(calls_list)),
                    "amdahl_pred_rattle": round(pred_rat, 3),
                    "amdahl_pred_backport": round(pred_bp, 3),
                }

            # 3b. h5repack CLI compress & decompress
            for op, zop in [("compress", "compress"), ("decompress", "decompress")]:
                shares = []
                calls_list = []
                for _ in range(3):
                    prof_json = tmp_dir / f"{wid}_repack_prof_{op}.json"
                    out_h5 = tmp_dir / f"{wid}_repack_prof_{op}.h5"
                    if op == "compress":
                        repack_args = ["-f", f"field:{w['h5repack_filter']}", str(raw_h5_paths[wid]), str(out_h5)]
                    else:
                        repack_args = ["-f", "field:NONE", str(stock_comp_h5_paths[wid]), str(out_h5)]
                    el_ns, _ = run_h5repack(arm_dirs["profile"], repack_args, cpu_pin=args.cpu, profile_out=prof_json)
                    pd = json.loads(prof_json.read_text())
                    k_ns = pd["compress_ns"] if op == "compress" else pd["decompress_ns"]
                    k_calls = pd["compress_calls"] if op == "compress" else pd["decompress_calls"]
                    shares.append(min(1.0, k_ns / el_ns) if el_ns > 0 else 0.0)
                    calls_list.append(k_calls)
                f_med = statistics.median(shares)
                s_rat = gate_r_results[wid][zop]["speedup_vs_stock_word8"]["rattle"]["median"]
                s_bp = gate_r_results[wid][zop]["speedup_vs_stock_word8"]["backport"]["median"]
                pred_rat = 1.0 / ((1.0 - f_med) + f_med / s_rat) if s_rat > 0 else 1.0
                pred_bp = 1.0 / ((1.0 - f_med) + f_med / s_bp) if s_bp > 0 else 1.0
                gate_p_results["h5repack"][wid][op] = {
                    "kernel_share_f": round(f_med, 4),
                    "kernel_calls": int(statistics.median(calls_list)),
                    "amdahl_pred_rattle": round(pred_rat, 3),
                    "amdahl_pred_backport": round(pred_bp, 3),
                }

            p_w = gate_p_results["hdf5_api"][wid]["write"]
            p_r = gate_p_results["hdf5_api"][wid]["read"]
            p_rc = gate_p_results["h5repack"][wid]["compress"]
            p_rd = gate_p_results["h5repack"][wid]["decompress"]
            print(
                f"  {wid:15s}: HDF5 write f={p_w['kernel_share_f']*100:5.1f}% (pred {p_w['amdahl_pred_rattle']:.2f}x/{p_w['amdahl_pred_backport']:.2f}x) | "
                f"read f={p_r['kernel_share_f']*100:5.1f}% (pred {p_r['amdahl_pred_rattle']:.2f}x/{p_r['amdahl_pred_backport']:.2f}x) | "
                f"h5repack c/d f={p_rc['kernel_share_f']*100:4.1f}%/{p_rd['kernel_share_f']*100:4.1f}%"
            )

        # ------------------------------------------------------------------
        # 4. Gate M1: End-to-End Unmodified HDF5 C API (H5Dwrite / H5Dread)
        # ------------------------------------------------------------------
        print(f"\n=== Step 4: Gate M1 (Unmodified HDF5 H5Dwrite/H5Dread via H5Z-ZFP plugin, {args.rounds} interleaved rounds) ===")
        gate_m_arms = ["stock", "rattle", "backport"]
        gate_m_hdf5_results = {}

        for w in WORKLOADS:
            wid = w["id"]
            gate_m_hdf5_results[wid] = {}
            for op in ["write", "read"]:
                # Warmup
                for arm in gate_m_arms:
                    hf = tmp_dir / f"{wid}_m1_{arm}.h5" if op == "write" else stock_comp_h5_paths[wid]
                    workers[arm].call(f"gate_m_hdf5 {wid} {op} {hf}")

                times = {arm: [] for arm in gate_m_arms}
                cycles = {arm: [] for arm in gate_m_arms}
                insts = {arm: [] for arm in gate_m_arms}

                for _ in range(args.rounds):
                    order = list(gate_m_arms)
                    rng.shuffle(order)
                    for arm in order:
                        hf = tmp_dir / f"{wid}_m1_{arm}.h5" if op == "write" else stock_comp_h5_paths[wid]
                        r = workers[arm].call(f"gate_m_hdf5 {wid} {op} {hf}")
                        if r["status"] != 0:
                            raise RuntimeError(f"Gate M1 failed {wid}/{op}/{arm}: {r}")
                        times[arm].append(r["elapsed_ns"])
                        cycles[arm].append(r["cycles"])
                        insts[arm].append(r["instructions"])

                entry = {
                    arm: summarize_times(times[arm], w["raw_bytes"], cycles[arm], insts[arm])
                    for arm in gate_m_arms
                }
                entry["speedup_vs_stock"] = {}
                for target in ["rattle", "backport"]:
                    sp, ci = bootstrap_ratio_ci(times["stock"], times[target], seed=args.seed)
                    entry["speedup_vs_stock"][target] = {"median": sp, "ci95": ci}
                gate_m_hdf5_results[wid][op] = entry

                print(
                    f"  {wid:15s} H5D{op:5s}: stock={entry['stock']['median_ms']:6.2f}ms ({entry['stock']['throughput_mb_s']:6.1f} MB/s) | "
                    f"rattle={entry['rattle']['median_ms']:6.2f}ms ({entry['speedup_vs_stock']['rattle']['median']:.2f}x {entry['speedup_vs_stock']['rattle']['ci95']}) | "
                    f"backport={entry['backport']['median_ms']:6.2f}ms ({entry['speedup_vs_stock']['backport']['median']:.2f}x {entry['speedup_vs_stock']['backport']['ci95']})"
                )

        # ------------------------------------------------------------------
        # 5. Gate M2: End-to-End Unmodified /usr/bin/h5repack CLI
        # ------------------------------------------------------------------
        print(f"\n=== Step 5: Gate M2 (Unmodified /usr/bin/h5repack CLI, {args.rounds} interleaved rounds) ===")
        gate_m_repack_results = {}

        for w in WORKLOADS:
            wid = w["id"]
            gate_m_repack_results[wid] = {}
            for op in ["compress", "decompress"]:
                # Warmup
                for arm in gate_m_arms:
                    out_h5 = tmp_dir / f"{wid}_m2_{op}_{arm}.h5"
                    rargs = (
                        ["-f", f"field:{w['h5repack_filter']}", str(raw_h5_paths[wid]), str(out_h5)]
                        if op == "compress"
                        else ["-f", "field:NONE", str(stock_comp_h5_paths[wid]), str(out_h5)]
                    )
                    run_h5repack(arm_dirs[arm], rargs, cpu_pin=args.cpu)

                times = {arm: [] for arm in gate_m_arms}
                for _ in range(args.rounds):
                    order = list(gate_m_arms)
                    rng.shuffle(order)
                    for arm in order:
                        out_h5 = tmp_dir / f"{wid}_m2_{op}_{arm}.h5"
                        rargs = (
                            ["-f", f"field:{w['h5repack_filter']}", str(raw_h5_paths[wid]), str(out_h5)]
                            if op == "compress"
                            else ["-f", "field:NONE", str(stock_comp_h5_paths[wid]), str(out_h5)]
                        )
                        el_ns, _ = run_h5repack(arm_dirs[arm], rargs, cpu_pin=args.cpu)
                        times[arm].append(el_ns)

                entry = {
                    arm: summarize_times(times[arm], w["raw_bytes"])
                    for arm in gate_m_arms
                }
                entry["speedup_vs_stock"] = {}
                for target in ["rattle", "backport"]:
                    sp, ci = bootstrap_ratio_ci(times["stock"], times[target], seed=args.seed)
                    entry["speedup_vs_stock"][target] = {"median": sp, "ci95": ci}
                gate_m_repack_results[wid][op] = entry

                print(
                    f"  {wid:15s} repack-{op[:4]}: stock={entry['stock']['median_ms']:6.2f}ms ({entry['stock']['throughput_mb_s']:6.1f} MB/s) | "
                    f"rattle={entry['rattle']['median_ms']:6.2f}ms ({entry['speedup_vs_stock']['rattle']['median']:.2f}x {entry['speedup_vs_stock']['rattle']['ci95']}) | "
                    f"backport={entry['backport']['median_ms']:6.2f}ms ({entry['speedup_vs_stock']['backport']['median']:.2f}x {entry['speedup_vs_stock']['backport']['ci95']})"
                )

        # Capture ldd proof for libh5zzfp.so under each arm
        ldd_proof = {}
        for arm in ["stock", "rattle", "backport"]:
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = f"{arm_dirs[arm]}:{PLUGIN_DIR}"
            ldd_out = subprocess.check_output(["ldd", str(PLUGIN_SO)], env=env, text=True)
            ldd_proof[arm] = [line.strip() for line in ldd_out.splitlines() if "libzfp" in line]

        final = {
            "host": host,
            "protocol": {
                "rounds": args.rounds,
                "seed": args.seed,
                "cpu_pin": args.cpu,
                "bootstrap_resamples": 10000,
                "tmp_fs": str(shm_root),
            },
            "isolation": {
                "worker_maps": {arm: workers[arm].info for arm in ["stock", "rattle", "backport", "profile", "stock-word64"]},
                "ldd_libh5zzfp": ldd_proof,
            },
            "workloads": WORKLOADS,
            "parity": parity_results,
            "gate_r": gate_r_results,
            "gate_p": gate_p_results,
            "gate_m_hdf5": gate_m_hdf5_results,
            "gate_m_h5repack": gate_m_repack_results,
        }
        args.out.write_text(json.dumps(final, indent=2) + "\n")
        print(f"\nWrote {args.out}")

    finally:
        for w in workers.values():
            w.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
