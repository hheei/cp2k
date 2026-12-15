#!/usr/bin/env python3
"""Post-Region 5 Systematic Modernization — Production-Scale Milestone Campaign.

Single reproducible pinned-core campaign on Zen 5 comparing:
  - MOD_DEFAULT  : Modernized HEAD with all MLIR regions active (default env:
                   PW=1, VDW=1 [BATCH=2], XC=1 [incl. MLIR LibXC], GRID=1)
  - MOD_FALLBACK : Same binary with CP2K_MLIR_{PW,VDW,XC,GRID}=0 (proves full-
                   stack numerical parity |dE| & max|dF| against pure fallback)
and comparing MOD_DEFAULT directly against the saved c088de5 pre-modernization
hand-written AVX-512 baseline (benchmarks/region5_pw_prodscale_raw.txt).

Workloads (matching Region 5 milestone suite):
  1. CuPc 256x256x450 optB86b-vdW (NS-FULLSPACE + IMPLICIT MIXED_PERIODIC + UKS,
     FFTW_PLAN_TYPE MEASURE with warm shared wisdom), 16x1T & 8x2T (2 reps)
  2. H2O-128 QZV3P-GTH Pade (HALFSPACE, 384 atoms, CUTOFF 400, MAX_SCF 6),
     16x1T & 8x2T (2 reps)
  3. H2O-128 TZV2P-MOLOPT-GTH PBE (HALFSPACE, 384 atoms, CUTOFF 400, MAX_SCF 6),
     16x1T (2 reps)
"""
import os
import re
import subprocess
import sys
import tempfile

WT = "/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/worktree"
BIN = "/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/build/cp2k/bin/cp2k.psmp"
OUT_RAW = os.path.join(WT, "experimental/mlir-pilot/benchmarks/modernization_prodscale_raw.txt")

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
    cmd = [
        "mpirun", "--bind-to", "core", "--map-by", f"ppr:{np}:node:PE={nth}",
        "-np", str(np), "/usr/bin/time", "-v", BIN, "-i", inp_path,
    ]
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        log(f"ERROR rc={p.returncode} cmd={' '.join(cmd)}")
        log(p.stdout[-2000:])
        sys.exit(1)
    return parse_cp2k(p.stdout)


def t_tot(t, name, idx=4):
    return t[name][idx] if name in t else 0.0


def summarize(t):
    fft_base = t_tot(t, "fft3d_ps", 4)
    fft_r2c = t_tot(t, "fft3d_ps_mlir_r2c", 4)
    fft_c2c = t_tot(t, "fft3d_ps_mlir_c2c", 4)
    xc_g = t_tot(t, "pw_mlir_xc_grad_ray", 4)
    xc_d = t_tot(t, "pw_mlir_xc_div_ray", 4)
    gath = t_tot(t, "pw_gather_p", 4)
    scat = t_tot(t, "pw_scatter_p", 4)
    a2a = t_tot(t, "mp_alltoall_z22v", 4) + t_tot(t, "mp_alltoall_z11v", 4)
    pw_pipe = fft_base + fft_r2c + fft_c2c + xc_g + xc_d + gath + scat + (
        t_tot(t, "xc_pw_gradient_spin_paired", 2) + t_tot(t, "xc_pw_divergence_spin_paired", 2)
    )
    return {
        "cp2k_avg": t_tot(t, "CP2K", 3),
        "cp2k_max": t_tot(t, "CP2K", 4),
        "pw_pipe": pw_pipe,
        "a2a": a2a,
        "vdw": t_tot(t, "calculate_dispersion_nonloc", 4),
        "vdw_q0": t_tot(t, "get_q0_on_grid_vdw", 4),
        "vdw_fw": t_tot(t, "vdw_r2c_fw_2ch", 4),
        "vdw_e": t_tot(t, "vdW_energy_half", 4),
        "vdw_bw": t_tot(t, "vdw_r2c_bw_2ch", 4),
        "vdw_div": t_tot(t, "vdw_r2c_div_hpot", 4),
        "xc_eval": t_tot(t, "xc_vxc_pw_create", 4),
        "libxc": t_tot(t, "libxc_lsd_eval", 4) + t_tot(t, "libxc_lda_eval", 4),
        "grid_col": t_tot(t, "collocate_pgf_product", 4) + t_tot(t, "calculate_rho_elec", 4),
        "grid_int": t_tot(t, "integrate_v_rspace", 4),
    }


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


def run_cupc(np, nth, c088_ref, nreps=2):
    label = f"{np}x{nth}T"
    log(f"\n--- CuPc 256x256x450 optB86b-vdW ({label}, {nreps} interleaved reps, MEASURE warm wisdom) ---")
    with tempfile.TemporaryDirectory(prefix=f"mod_cupc_{label}_") as td:
        wisdom = os.path.join(td, "fftw_wisdom.dat")
        with open(os.path.join(WT, "experimental/mlir-pilot/benchmarks/cupc_prodscale_bench.inp")) as f:
            inp_txt = f.read().replace("__WISDOM_PATH__", wisdom)
        inp_full = os.path.join(td, "cupc.inp")
        with open(inp_full, "w") as f:
            f.write(inp_txt)
        inp_warm = os.path.join(td, "cupc_warm.inp")
        with open(inp_warm, "w") as f:
            f.write(inp_txt.replace("MAX_SCF 4", "MAX_SCF 1").replace("RUN_TYPE ENERGY_FORCE", "RUN_TYPE ENERGY"))

        for w_env in [
            {"CP2K_MLIR_PW": "0", "CP2K_MLIR_VDW": "0", "CP2K_MLIR_XC": "0", "CP2K_MLIR_GRID": "0"},
            {"CP2K_MLIR_PW": "1", "CP2K_MLIR_VDW": "1", "CP2K_VDW_BATCH": "2", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"},
        ]:
            run_one(inp_warm, td, np, nth, w_env)

        configs = [
            ("MOD_DEFAULT ", {"CP2K_MLIR_PW": "1", "CP2K_MLIR_VDW": "1", "CP2K_VDW_BATCH": "2", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"}),
            ("MOD_FALLBACK", {"CP2K_MLIR_PW": "0", "CP2K_MLIR_VDW": "0", "CP2K_MLIR_XC": "0", "CP2K_MLIR_GRID": "0"}),
        ]
        res = {k: [] for k, _ in configs}
        ref_e, ref_f = None, None
        for r in range(1, nreps + 1):
            for name, env in configs:
                e, f, t, rss = run_one(inp_full, td, np, nth, env)
                if ref_e is None:
                    ref_e, ref_f = e, f
                de = abs(e - ref_e)
                df = max((abs(a - b) for a, b in zip(f, ref_f)), default=0.0)
                s = summarize(t)
                s.update(rss=rss, de=de, df=df, nf=len(f), e=e)
                res[name].append(s)
                log(
                    f"  r{r} {name} | CP2K avg={s['cp2k_avg']:6.3f} max={s['cp2k_max']:6.3f}s | "
                    f"PW={s['pw_pipe']:6.3f}s (a2a={s['a2a']:.3f}) | "
                    f"vdw={s['vdw']:.3f}s (q0={s['vdw_q0']:.3f}, fw={s['vdw_fw']:.3f}, E={s['vdw_e']:.3f}, bw={s['vdw_bw']:.3f}, div={s['vdw_div']:.3f}) | "
                    f"xc={s['xc_eval']:.3f}s (libxc={s['libxc']:.3f}) | RSS={rss:5.0f} MiB | |dE|={de:.2e} max|dF|={df:.2e}"
                )

        m = res["MOD_DEFAULT "]
        fb = res["MOD_FALLBACK"]
        m_max = sum(x["cp2k_max"] for x in m) / nreps
        m_avg = sum(x["cp2k_avg"] for x in m) / nreps
        m_pw = sum(x["pw_pipe"] for x in m) / nreps
        m_vdw = sum(x["vdw"] for x in m) / nreps
        m_q0 = sum(x["vdw_q0"] for x in m) / nreps
        m_lxc = sum(x["libxc"] for x in m) / nreps
        m_rss = sum(x["rss"] for x in m) / nreps
        fb_max = sum(x["cp2k_max"] for x in fb) / nreps
        fb_vdw = sum(x["vdw"] for x in fb) / nreps
        fb_lxc = sum(x["libxc"] for x in fb) / nreps
        max_de = max(x["de"] for x in m + fb)
        max_df = max(x["df"] for x in m + fb)
        log(
            f"  SUMMARY | MOD_DEFAULT avg={m_avg:.3f} max={m_max:.3f}s vs c088de5({c088_ref['max']:.3f}s): {c088_ref['max']/m_max:.3f}x ({(m_max/c088_ref['max']-1)*100:+.1f}%) | "
            f"vs MOD_FALLBACK({fb_max:.3f}s): {fb_max/m_max:.3f}x"
        )
        log(
            f"          | PW={m_pw:.3f}s (c088={c088_ref['pw']:.3f}s) | vdw={m_vdw:.3f}s (c088={c088_ref['vdw']:.3f}s, fb={fb_vdw:.3f}s, q0={m_q0:.3f}s) | "
            f"libxc={m_lxc:.3f}s (fb={fb_lxc:.3f}s) | RSS={m_rss:.0f} MiB (c088={c088_ref['rss']} MiB) | max|dE|={max_de:.2e} max|dF|={max_df:.2e}"
        )


def run_h2o(mode, title, np, nth, c088_ref, nreps=2):
    label = f"{np}x{nth}T"
    log(f"\n--- {title} ({label}, {nreps} interleaved reps, HALFSPACE, CUTOFF 400, MAX_SCF 6) ---")
    with tempfile.TemporaryDirectory(prefix=f"mod_{mode}_{label}_") as td:
        inp_txt = build_h2o_inp(os.path.join(WT, "benchmarks/QS/H2O-128.inp"), mode)
        inp_path = os.path.join(td, "h2o.inp")
        with open(inp_path, "w") as f:
            f.write(inp_txt)

        configs = [
            ("MOD_DEFAULT ", {"CP2K_MLIR_PW": "1", "CP2K_MLIR_VDW": "1", "CP2K_MLIR_XC": "1", "CP2K_MLIR_GRID": "1"}),
            ("MOD_FALLBACK", {"CP2K_MLIR_PW": "0", "CP2K_MLIR_VDW": "0", "CP2K_MLIR_XC": "0", "CP2K_MLIR_GRID": "0"}),
        ]
        res = {k: [] for k, _ in configs}
        ref_e, ref_f = None, None
        for r in range(1, nreps + 1):
            for name, env in configs:
                e, f, t, rss = run_one(inp_path, td, np, nth, env)
                if ref_e is None:
                    ref_e, ref_f = e, f
                de = abs(e - ref_e)
                df = max((abs(a - b) for a, b in zip(f, ref_f)), default=0.0)
                s = summarize(t)
                s.update(rss=rss, de=de, df=df, nf=len(f), e=e)
                res[name].append(s)
                log(
                    f"  r{r} {name} | CP2K avg={s['cp2k_avg']:6.3f} max={s['cp2k_max']:6.3f}s | "
                    f"PW={s['pw_pipe']:6.3f}s (a2a={s['a2a']:.3f}) | xc={s['xc_eval']:.3f}s | "
                    f"grid_int={s['grid_int']:.3f}s | RSS={rss:5.0f} MiB | |dE|={de:.2e} max|dF|={df:.2e}"
                )

        m = res["MOD_DEFAULT "]
        fb = res["MOD_FALLBACK"]
        m_max = sum(x["cp2k_max"] for x in m) / nreps
        m_avg = sum(x["cp2k_avg"] for x in m) / nreps
        m_pw = sum(x["pw_pipe"] for x in m) / nreps
        m_rss = sum(x["rss"] for x in m) / nreps
        fb_max = sum(x["cp2k_max"] for x in fb) / nreps
        max_de = max(x["de"] for x in m + fb)
        max_df = max(x["df"] for x in m + fb)
        log(
            f"  SUMMARY | MOD_DEFAULT avg={m_avg:.3f} max={m_max:.3f}s vs c088de5({c088_ref['max']:.3f}s): {c088_ref['max']/m_max:.3f}x ({(m_max/c088_ref['max']-1)*100:+.1f}%) | "
            f"vs MOD_FALLBACK({fb_max:.3f}s): {fb_max/m_max:.3f}x"
        )
        log(
            f"          | PW={m_pw:.3f}s (c088={c088_ref['pw']:.3f}s) | RSS={m_rss:.0f} MiB (c088={c088_ref['rss']} MiB) | "
            f"max|dE|={max_de:.2e} max|dF|={max_df:.2e}"
        )


def main():
    log("=== Post-Region 5 Systematic Modernization — Production-Scale Milestone Campaign (Zen 5, Pinned Cores) ===")
    log("Host: AMD Ryzen 9 9950X (16c/32t), GCC/GFortran 15.2.0 (C++20), OpenMPI 5.0.8, FFTW 3.3.10, LibXC 7.0.0, MLIR/LLVM 20.1.2")
    log("Reference pre-modernization commit: c088de5 (benchmarks/region5_pw_prodscale_raw.txt)")

    run_cupc(16, 1, {"max": 25.924, "pw": 9.755, "vdw": 9.279, "rss": 1838}, nreps=2)
    run_cupc(8, 2, {"max": 24.327, "pw": 9.442, "vdw": 9.053, "rss": 3414}, nreps=2)
    run_h2o("qzv3p", "H2O-128 QZV3P-GTH (s/p/d/f)", 16, 1, {"max": 16.410, "pw": 0.573, "rss": 690}, nreps=2)
    run_h2o("qzv3p", "H2O-128 QZV3P-GTH (s/p/d/f)", 8, 2, {"max": 17.318, "pw": 0.552, "rss": 1171}, nreps=2)
    run_h2o("molopt_pbe", "H2O-128 TZV2P-MOLOPT-GTH PBE", 16, 1, {"max": 73.502, "pw": 1.397, "rss": 673}, nreps=2)

    with open(OUT_RAW, "w") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    log(f"\nSaved raw benchmark output to {OUT_RAW}")


if __name__ == "__main__":
    main()
