#!/usr/bin/env python3
"""Region 5 Production-Scale Milestone Benchmark Campaign (Zen 5, Pinned Cores).

Compares integrated 76d37de baseline (CP2K_MLIR_PW=0) vs Region 5 PW/FFT (CP2K_MLIR_PW=1)
plus the Hybrid vdW follow-up (VDW=0 P6-C2 vs VDW=1 B=8 vs VDW=1 B=2) on:
  1. CuPc 256x256x450 optB86b-vdW (NS-FULLSPACE + IMPLICIT MIXED_PERIODIC + UKS,
     FFTW_PLAN_TYPE MEASURE with warm shared wisdom), 16x1T & 8x2T (2 interleaved reps)
  2. H2O-128 QZV3P-GTH Pade (HALFSPACE, 384 atoms, CUTOFF 400, MAX_SCF 6), 16x1T & 8x2T (2 reps)
  3. H2O-128 TZV2P-MOLOPT-GTH PBE (HALFSPACE, 384 atoms, CUTOFF 400, MAX_SCF 6), 16x1T & 8x2T (2 reps)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

WT = "/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/worktree"
BIN = "/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/build/cp2k/bin/cp2k.psmp"
OUT_RAW = os.path.join(WT, "experimental/mlir-pilot/benchmarks/region5_pw_prodscale_raw.txt")

LOG_LINES = []


def log(msg=""):
    print(msg, flush=True)
    LOG_LINES.append(msg)


def parse_cp2k(txt):
    energy = None
    forces = []
    for line in txt.splitlines():
        if "ENERGY| Total FORCE_EVAL" in line:
            energy = float(line.split()[-1])
        elif line.strip().startswith("FORCES|"):
            toks = line.split()
            if len(toks) >= 5 and toks[1].isdigit():
                forces.extend([float(toks[2]), float(toks[3]), float(toks[4])])
    if energy is None:
        for m in re.finditer(r"Total energy:\s+([-+]?\d+\.\d+)", txt):
            energy = float(m.group(1))
    # CP2K TIMING table columns: SUBROUTINE CALLS ASD SELF_AVG SELF_MAX TOT_AVG TOT_MAX
    timings = {}
    for line in txt.splitlines():
        p = line.split()
        if len(p) == 7 and p[1].isdigit():
            try:
                timings[p[0]] = (int(p[1]), float(p[3]), float(p[4]), float(p[5]), float(p[6]))
            except ValueError:
                pass
    rss_kb = 0
    for m in re.finditer(r"Maximum resident set size \(kbytes\):\s+(\d+)", txt):
        rss_kb = max(rss_kb, int(m.group(1)))
    return energy, forces, timings, rss_kb / 1024.0


def run_one(inp_path, cwd, np, nth, extra_env):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(nth)
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = "cores"
    env["CP2K_DATA_DIR"] = os.path.join(WT, "data")
    env.update(extra_env)
    cmd = ["mpirun", "--bind-to", "core", "--map-by", f"ppr:{np}:node:PE={nth}",
           "-np", str(np), "/usr/bin/time", "-v", BIN, "-i", inp_path]
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        log(f"ERROR rc={p.returncode} cmd={' '.join(cmd)}")
        log(p.stdout[-2000:])
        sys.exit(1)
    return parse_cp2k(p.stdout)


def t_tot(t, name, idx=4):
    """idx=3 -> tot_avg, idx=4 -> tot_max, idx=1 -> self_avg, idx=2 -> self_max."""
    return t[name][idx] if name in t else 0.0


def t_calls(t, name):
    return t[name][0] if name in t else 0


def build_h2o_inp(base_inp, mode):
    with open(base_inp) as f:
        txt = f.read()
    txt = txt.replace("RUN_TYPE MD", "RUN_TYPE ENERGY_FORCE")
    txt = txt.replace("PRINT_LEVEL LOW", "PRINT_LEVEL MEDIUM")
    txt = re.sub(r"&MOTION.*?&END MOTION\s*", "", txt, flags=re.S)
    txt = txt.replace("&END GLOBAL", "  &TIMINGS\n    THRESHOLD 0.0\n  &END TIMINGS\n&END GLOBAL")
    txt = txt.replace("METHOD QS", "METHOD QS\n  &PRINT\n    &FORCES ON\n      NDIGITS 16\n    &END FORCES\n  &END PRINT")
    txt = txt.replace("CUTOFF 280", "CUTOFF 400")
    txt = txt.replace("REL_CUTOFF 30", "REL_CUTOFF 60")
    txt = txt.replace("SCF_GUESS ATOMIC", "SCF_GUESS ATOMIC\n      MAX_SCF 6")
    if mode == "qzv3p":
        txt = txt.replace("BASIS_SET TZV2P-GTH", "BASIS_SET QZV3P-GTH")
    elif mode == "molopt_pbe":
        txt = txt.replace("BASIS_SET_FILE_NAME GTH_BASIS_SETS", "BASIS_SET_FILE_NAME BASIS_MOLOPT")
        txt = txt.replace("POTENTIAL_FILE_NAME POTENTIAL", "POTENTIAL_FILE_NAME GTH_POTENTIALS")
        txt = txt.replace("&XC_FUNCTIONAL Pade", "&XC_FUNCTIONAL PBE")
        txt = txt.replace("BASIS_SET TZV2P-GTH", "BASIS_SET TZV2P-MOLOPT-GTH")
        txt = txt.replace("POTENTIAL GTH-PADE-q1", "POTENTIAL GTH-PBE-q1")
        txt = txt.replace("POTENTIAL GTH-PADE-q6", "POTENTIAL GTH-PBE-q6")
    return txt


def summarize_pw(t):
    fft_base = t_tot(t, "fft3d_ps", 4)
    fft_r2c = t_tot(t, "fft3d_ps_mlir_r2c", 4)
    fft_c2c = t_tot(t, "fft3d_ps_mlir_c2c", 4)
    xc_g = t_tot(t, "pw_mlir_xc_grad_ray", 4)
    xc_d = t_tot(t, "pw_mlir_xc_div_ray", 4)
    gath = t_tot(t, "pw_gather_p", 4)
    scat = t_tot(t, "pw_scatter_p", 4)
    a2a = t_tot(t, "mp_alltoall_z22v", 4) + t_tot(t, "mp_alltoall_z11v", 4)
    rs2pw = t_tot(t, "transfer_rs2pw_300", 4)
    pw2rs = t_tot(t, "transfer_pw2rs_300", 4)
    xcg_tot = t_tot(t, "xc_pw_gradient_spin_paired", 4)
    xcd_tot = t_tot(t, "xc_pw_divergence_spin_paired", 4)
    pw_pipe = fft_base + fft_r2c + fft_c2c + xc_g + xc_d + gath + scat + (
        t_tot(t, "xc_pw_gradient_spin_paired", 2) + t_tot(t, "xc_pw_divergence_spin_paired", 2)
    )
    return {
        "cp2k_avg": t_tot(t, "CP2K", 3),
        "cp2k_max": t_tot(t, "CP2K", 4),
        "fft_base": fft_base,
        "fft_r2c": fft_r2c,
        "fft_c2c": fft_c2c,
        "xc_g": xc_g,
        "xc_d": xc_d,
        "xcg_tot": xcg_tot,
        "xcd_tot": xcd_tot,
        "gath": gath,
        "scat": scat,
        "a2a": a2a,
        "rs2pw": rs2pw,
        "pw2rs": pw2rs,
        "pw_pipe": pw_pipe,
        "vdw": t_tot(t, "calculate_dispersion_nonloc", 4),
        "vdw_fw": t_tot(t, "vdw_r2c_fw_2ch", 4) + t_tot(t, "vdw_r2c_fw_batch", 4),
        "vdw_e": t_tot(t, "vdW_energy_half", 4) + t_tot(t, "vdW_energy_half_split", 4),
        "vdw_bw": t_tot(t, "vdw_r2c_bw_2ch", 4) + t_tot(t, "vdw_r2c_bw_batch", 4),
        "vdw_div": t_tot(t, "vdw_r2c_div_hpot", 4),
    }


def run_cupc_suite(np, nth, nreps=2):
    label = f"{np}x{nth}T"
    log(f"\n--- CuPc 256x256x450 optB86b-vdW (NS-FULLSPACE + IMPLICIT MIXED_PERIODIC + UKS, {label}, {nreps} interleaved reps, MEASURE warm wisdom) ---")
    with tempfile.TemporaryDirectory(prefix=f"r5_cupc_{label}_") as td:
        wisdom = os.path.join(td, "fftw_wisdom.dat")
        with open(os.path.join(WT, "experimental/mlir-pilot/benchmarks/cupc_prodscale_bench.inp")) as f:
            inp_txt = f.read().replace("__WISDOM_PATH__", wisdom)
        inp_full = os.path.join(td, "cupc.inp")
        with open(inp_full, "w") as f:
            f.write(inp_txt)
        inp_warm = os.path.join(td, "cupc_warm.inp")
        with open(inp_warm, "w") as f:
            f.write(inp_txt.replace("MAX_SCF 4", "MAX_SCF 1").replace("RUN_TYPE ENERGY_FORCE", "RUN_TYPE ENERGY"))

        # Populate warm FFTW3 wisdom for BOTH baseline and Region 5 plans (not timed)
        for w_env in [
            {"CP2K_MLIR_PW": "0", "CP2K_MLIR_VDW": "0", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"},
            {"CP2K_MLIR_PW": "1", "CP2K_MLIR_VDW": "1", "CP2K_VDW_BATCH": "8", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"},
            {"CP2K_MLIR_PW": "1", "CP2K_MLIR_VDW": "1", "CP2K_VDW_BATCH": "2", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"},
        ]:
            run_one(inp_warm, td, np, nth, w_env)

        configs = [
            ("BASE_76d37de", {"CP2K_MLIR_PW": "0", "CP2K_MLIR_VDW": "0", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"}),
            ("R5_PW_ONLY  ", {"CP2K_MLIR_PW": "1", "CP2K_MLIR_VDW": "0", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"}),
            ("R5+R2B_B8   ", {"CP2K_MLIR_PW": "1", "CP2K_MLIR_VDW": "1", "CP2K_VDW_BATCH": "8", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"}),
            ("R5+VDW_HYB2 ", {"CP2K_MLIR_PW": "1", "CP2K_MLIR_VDW": "1", "CP2K_VDW_BATCH": "2", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"}),
        ]
        results = {k: [] for k, _ in configs}
        ref_e, ref_f = None, None
        for r in range(1, nreps + 1):
            for name, env in configs:
                e, f, t, rss = run_one(inp_full, td, np, nth, env)
                if ref_e is None:
                    ref_e, ref_f = e, f
                de = abs(e - ref_e)
                df = max((abs(a - b) for a, b in zip(f, ref_f)), default=0.0)
                s = summarize_pw(t)
                s["rss"] = rss
                s["de"] = de
                s["df"] = df
                s["nf"] = len(f)
                results[name].append(s)
                log(f"  r{r} {name} | CP2K avg={s['cp2k_avg']:6.3f} max={s['cp2k_max']:6.3f}s | "
                    f"PW_pipe={s['pw_pipe']:6.3f}s (fftB={s['fft_base']:.3f}, r2c={s['fft_r2c']:.3f}, xcG={s['xc_g']:.3f}, xcD={s['xc_d']:.3f}, g+s={s['gath']+s['scat']:.3f}, a2a={s['a2a']:.3f}) | "
                    f"rs2pw+pw2rs={s['rs2pw']+s['pw2rs']:.3f}s | vdw={s['vdw']:.3f}s (fw={s['vdw_fw']:.3f}, E={s['vdw_e']:.3f}, bw={s['vdw_bw']:.3f}, div={s['vdw_div']:.3f}) | "
                    f"RSS={rss:6.0f} MiB | |dE|={de:.2e} max|dF|={df:.2e} (nF={len(f)})")

        base_avg = sum(x["cp2k_max"] for x in results["BASE_76d37de"]) / nreps
        base_pipe = sum(x["pw_pipe"] for x in results["BASE_76d37de"]) / nreps
        base_vdw = sum(x["vdw"] for x in results["BASE_76d37de"]) / nreps
        base_a2a = sum(x["a2a"] for x in results["BASE_76d37de"]) / nreps
        log("  SUMMARY (mean across reps):")
        for name, _ in configs:
            xs = results[name]
            c_avg = sum(x["cp2k_avg"] for x in xs) / nreps
            c_max = sum(x["cp2k_max"] for x in xs) / nreps
            pp = sum(x["pw_pipe"] for x in xs) / nreps
            vv = sum(x["vdw"] for x in xs) / nreps
            aa = sum(x["a2a"] for x in xs) / nreps
            rr = sum(x["rss"] for x in xs) / nreps
            mde = max(x["de"] for x in xs)
            mdf = max(x["df"] for x in xs)
            sp_c = base_avg / c_max
            sp_p = base_pipe / pp if pp > 0 else 0.0
            sp_v = base_vdw / vv if vv > 0 else 0.0
            log(f"    {name} | CP2K avg={c_avg:6.3f} max={c_max:6.3f}s ({sp_c:.3f}x, {(c_max/base_avg-1)*100:+5.1f}%) | "
                f"PW_pipe={pp:6.3f}s ({sp_p:.3f}x) | a2a={aa:5.3f}s ({base_a2a/aa if aa>0 else 0:.2f}x) | "
                f"vdw={vv:5.3f}s ({sp_v:.3f}x) | RSS={rr:6.0f} MiB | max|dE|={mde:.2e} max|dF|={mdf:.2e}")


def run_h2o_suite(mode, title, np, nth, nreps=2):
    label = f"{np}x{nth}T"
    log(f"\n--- {title} ({label}, {nreps} interleaved reps, HALFSPACE, CUTOFF 400, MAX_SCF 6) ---")
    with tempfile.TemporaryDirectory(prefix=f"r5_{mode}_{label}_") as td:
        inp_txt = build_h2o_inp(os.path.join(WT, "benchmarks/QS/H2O-128.inp"), mode)
        inp_path = os.path.join(td, "h2o.inp")
        with open(inp_path, "w") as f:
            f.write(inp_txt)

        configs = [
            ("BASE_76d37de", {"CP2K_MLIR_PW": "0", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"}),
            ("R5_PW       ", {"CP2K_MLIR_PW": "1", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"}),
        ]
        results = {k: [] for k, _ in configs}
        ref_e, ref_f = None, None
        for r in range(1, nreps + 1):
            for name, env in configs:
                e, f, t, rss = run_one(inp_path, td, np, nth, env)
                if ref_e is None:
                    ref_e, ref_f = e, f
                de = abs(e - ref_e)
                df = max((abs(a - b) for a, b in zip(f, ref_f)), default=0.0)
                s = summarize_pw(t)
                s["rss"] = rss
                s["de"] = de
                s["df"] = df
                results[name].append(s)
                log(f"  r{r} {name} | CP2K avg={s['cp2k_avg']:6.3f} max={s['cp2k_max']:6.3f}s | "
                    f"PW_pipe={s['pw_pipe']:6.3f}s (fftB={s['fft_base']:.3f}, r2c={s['fft_r2c']:.3f}, g+s={s['gath']+s['scat']:.3f}, a2a={s['a2a']:.3f}) | "
                    f"rs2pw+pw2rs={s['rs2pw']+s['pw2rs']:.3f}s | RSS={rss:5.0f} MiB | |dE|={de:.2e} max|dF|={df:.2e} (nF={len(f)})")

        b_max = sum(x["cp2k_max"] for x in results["BASE_76d37de"]) / nreps
        o_max = sum(x["cp2k_max"] for x in results["R5_PW       "]) / nreps
        b_avg = sum(x["cp2k_avg"] for x in results["BASE_76d37de"]) / nreps
        o_avg = sum(x["cp2k_avg"] for x in results["R5_PW       "]) / nreps
        b_pp = sum(x["pw_pipe"] for x in results["BASE_76d37de"]) / nreps
        o_pp = sum(x["pw_pipe"] for x in results["R5_PW       "]) / nreps
        b_rs = sum(x["rs2pw"] + x["pw2rs"] for x in results["BASE_76d37de"]) / nreps
        o_rs = sum(x["rs2pw"] + x["pw2rs"] for x in results["R5_PW       "]) / nreps
        b_rss = sum(x["rss"] for x in results["BASE_76d37de"]) / nreps
        o_rss = sum(x["rss"] for x in results["R5_PW       "]) / nreps
        mde = max(x["de"] for x in results["R5_PW       "])
        mdf = max(x["df"] for x in results["R5_PW       "])
        log(f"  SUMMARY | CP2K_max: {b_max:.3f} -> {o_max:.3f}s ({b_max/o_max:.3f}x, {(o_max/b_max-1)*100:+.1f}%) | "
            f"CP2K_avg: {b_avg:.3f} -> {o_avg:.3f}s ({b_avg/o_avg:.3f}x)")
        log(f"          | PW_pipe:  {b_pp:.3f} -> {o_pp:.3f}s ({b_pp/o_pp:.3f}x) | "
            f"rs<->pw: {b_rs:.3f} -> {o_rs:.3f}s ({b_rs/o_rs if o_rs>0 else 0:.3f}x) | "
            f"RSS: {b_rss:.0f} -> {o_rss:.0f} MiB | max|dE|={mde:.2e} max|dF|={mdf:.2e}")


def main():
    log("=== Region 5 Distributed FFT/PW & Hybrid vdW Production-Scale Milestone Campaign (Zen 5 AVX-512, Pinned Cores) ===")
    log("Host: AMD Ryzen 9 9950X (16c/32t), GCC/GFortran 15.2.0, OpenMPI 5.0.8, FFTW 3.3.10, MLIR/LLVM 20.1.2")
    log("Base commit: 76d37de (integrated 2026.2.1-debug + Regions 1-4)")

    run_cupc_suite(16, 1, nreps=2)
    run_cupc_suite(8, 2, nreps=2)
    run_h2o_suite("qzv3p", "H2O-128 QZV3P-GTH (s/p/d/f)", 16, 1, nreps=2)
    run_h2o_suite("qzv3p", "H2O-128 QZV3P-GTH (s/p/d/f)", 8, 2, nreps=2)
    run_h2o_suite("molopt_pbe", "H2O-128 TZV2P-MOLOPT-GTH PBE", 16, 1, nreps=2)
    run_h2o_suite("molopt_pbe", "H2O-128 TZV2P-MOLOPT-GTH PBE", 8, 2, nreps=2)

    with open(OUT_RAW, "w") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    log(f"\nSaved raw results to {OUT_RAW}")


if __name__ == "__main__":
    main()
