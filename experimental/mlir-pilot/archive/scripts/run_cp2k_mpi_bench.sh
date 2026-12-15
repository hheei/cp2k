#!/usr/bin/env bash
# End-to-end CP2K MPI SCF + Forces validation and interleaved benchmark:
# compares identical cp2k.psmp binary with CP2K_MLIR_VDW=0 (original Fortran)
# vs CP2K_MLIR_VDW=1 (MLIR AOT fused pilot) under pre-warmed FFTW wisdom.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$PILOT_DIR/../.." && pwd -P)"
CP2K_BIN="${CP2K_BIN:-/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/build/cp2k/bin/cp2k.psmp}"
OUT_DIR="${1:-$PILOT_DIR/benchmarks}"
WORK_DIR="${WORK_DIR:-/tmp/mlir-pilot-cp2k-mpi-bench}"
PAIRS="${PAIRS:-5}"
RANKS="${RANKS:-4}"
THREADS="${THREADS:-1}"

mkdir -p "$OUT_DIR" "$WORK_DIR"
export CP2K_DATA_DIR="$REPO_ROOT/data"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

WISDOM_FILE="$WORK_DIR/bench_r${RANKS}x${THREADS}.wisdom"
INP_FILE="$WORK_DIR/cupc_nsfull_bench.inp"

# Copy representative 32-atom CuPc/water slab (UKS optB86b-vdW DRSLL, CUTOFF 600 Ry,
# PW_GRID NS-FULLSPACE, IMPLICIT MIXED_PERIODIC, ENERGY_FORCE, MAX_SCF 6)
cp "$PILOT_DIR/benchmarks/cupc_nsfull_bench.inp" "$INP_FILE"
sed -i "s|__WISDOM_PATH__|$WISDOM_FILE|g" "$INP_FILE"

if [[ ! -s "$WISDOM_FILE" ]]; then
  echo "=== Warmup run (generating FFTW wisdom for ${RANKS} ranks x ${THREADS} threads) ==="
  CP2K_MLIR_VDW=0 mpiexec -n "$RANKS" --bind-to none "$CP2K_BIN" -i "$INP_FILE" -o "$WORK_DIR/warmup.out"
fi

echo "=== Running $PAIRS interleaved pairs (CP2K_MLIR_VDW=0 vs 1, ${RANKS} MPI ranks x ${THREADS} OMP threads) ==="
for ((p=1; p<=PAIRS; p++)); do
  if (( p % 2 == 1 )); then
    order=("0" "1")
  else
    order=("1" "0")
  fi
  for flag in "${order[@]}"; do
    tag="base"
    [[ "$flag" == "1" ]] && tag="mlir"
    outf="$WORK_DIR/run_${tag}_p${p}.out"
    echo "  [pair $p/$PAIRS] CP2K_MLIR_VDW=$flag ($tag) ..."
    CP2K_MLIR_VDW="$flag" mpiexec -n "$RANKS" --bind-to none "$CP2K_BIN" -i "$INP_FILE" -o "$outf"
  done
done

# Parse timings, energies, SCF convergence trace, and atomic forces
SUMMARY_TXT="$OUT_DIR/cp2k_mpi_r${RANKS}x${THREADS}_raw.txt"
python3 - "$WORK_DIR" "$PAIRS" "$RANKS" "$THREADS" "$SUMMARY_TXT" << 'PY'
import math, os, re, statistics, sys

work_dir, pairs, ranks, threads, out_path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]

def parse_out(path):
    txt = open(path).read()
    e_tot = None
    e_disp = None
    scf_steps = []
    forces = []
    timings = {}

    m = re.search(r"ENERGY\|\s+Total FORCE_EVAL \( QS \) energy \[hartree\]\s+([-+0-9.Ee]+)", txt)
    if m: e_tot = float(m.group(1))
    m = re.search(r"Dispersion energy:\s+([-+0-9.Ee]+)", txt)
    if m: e_disp = float(m.group(1))

    for m in re.finditer(r"^\s+(\d+)\s+OT\s+\S+\s+[0-9.E+-]+\s+[0-9.E+-]+\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)", txt, re.M):
        scf_steps.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))

    for m in re.finditer(r"^\s*FORCES\|\s+(\d+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)", txt, re.M):
        forces.append((int(m.group(1)), "", float(m.group(2)), float(m.group(3)), float(m.group(4))))

    tm = re.search(r"T I M I N G.*?SUBROUTINE.*?\n(.*?)\n\s*-{10,}", txt, re.S)
    if tm:
        for line in tm.group(1).splitlines():
            parts = line.split()
            if len(parts) >= 7:
                name = parts[0]
                if name in ("CP2K", "qs_forces", "qs_energies", "scf_env_do_scf",
                            "calculate_dispersion_nonloc", "vdW_energy_half",
                            "vdw_r2c_fw_1ch", "vdw_r2c_bw_1ch", "get_q0_on_grid_vdw"):
                    timings[name] = {
                        "calls": int(parts[1]),
                        "self_avg": float(parts[3]),
                        "self_max": float(parts[4]),
                        "tot_avg": float(parts[5]),
                        "tot_max": float(parts[6]),
                    }
    return {"e_tot": e_tot, "e_disp": e_disp, "scf": scf_steps, "forces": forces, "timings": timings}

base_runs = [parse_out(os.path.join(work_dir, f"run_base_p{p}.out")) for p in range(1, pairs + 1)]
mlir_runs = [parse_out(os.path.join(work_dir, f"run_mlir_p{p}.out")) for p in range(1, pairs + 1)]

def fmt_stats(vals):
    med = statistics.median(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"median={med:7.3f}s  mean={mean:7.3f} ± {sd:5.3f}s  [min={min(vals):6.3f}, max={max(vals):6.3f}]"

lines = []
lines.append(f"# CP2K End-to-End MPI Benchmark ({ranks} MPI ranks x {threads} OMP threads, {pairs} interleaved pairs)")
lines.append("")
lines.append("=== Numerical Validation (Pair 1: CP2K_MLIR_VDW=0 vs CP2K_MLIR_VDW=1) ===")
b0, m0 = base_runs[0], mlir_runs[0]
dE = abs(m0["e_tot"] - b0["e_tot"])
dE_disp = abs(m0["e_disp"] - b0["e_disp"])
max_dF = 0.0
for fb, fm in zip(b0["forces"], m0["forces"]):
    for k in (2, 3, 4):
        max_dF = max(max_dF, abs(fm[k] - fb[k]))
lines.append(f"Total Energy (Base) : {b0['e_tot']:.15f} Ha")
lines.append(f"Total Energy (MLIR) : {m0['e_tot']:.15f} Ha")
lines.append(f"|dE_total|          : {dE:.3e} Ha  (rel = {dE/abs(b0['e_tot']):.3e})")
lines.append(f"Disp Energy  (Base) : {b0['e_disp']:.15f} Ha")
lines.append(f"Disp Energy  (MLIR) : {m0['e_disp']:.15f} Ha")
lines.append(f"|dE_disp|           : {dE_disp:.3e} Ha  (rel = {dE_disp/abs(b0['e_disp']):.3e})")
lines.append(f"Forces count        : {len(b0['forces'])} atoms ({3*len(b0['forces'])} components)")
lines.append(f"max |dF_i|          : {max_dF:.3e} Ha/bohr")
lines.append(f"SCF steps           : Base={len(b0['scf'])}, MLIR={len(m0['scf'])}")
for sb, sm in zip(b0["scf"], m0["scf"]):
    lines.append(f"  SCF iter {sb[0]}: dConv={abs(sm[1]-sb[1]):.3e}  dE_step={abs(sm[2]-sb[2]):.3e} Ha")
lines.append("")
lines.append("=== Per-Pair Raw Timings (s) ===")
lines.append("pair | base_vdW_avg base_vdW_max | mlir_vdW_avg mlir_vdW_max | base_disp_max mlir_disp_max | base_CP2K_max mlir_CP2K_max")
for i in range(pairs):
    bt, mt = base_runs[i]["timings"], mlir_runs[i]["timings"]
    lines.append(
        f"  {i+1}  | {bt['vdW_energy_half']['tot_avg']:12.3f} {bt['vdW_energy_half']['tot_max']:12.3f} | "
        f"{mt['vdW_energy_half']['tot_avg']:12.3f} {mt['vdW_energy_half']['tot_max']:12.3f} | "
        f"{bt['calculate_dispersion_nonloc']['tot_max']:13.3f} {mt['calculate_dispersion_nonloc']['tot_max']:13.3f} | "
        f"{bt['CP2K']['tot_max']:13.3f} {mt['CP2K']['tot_max']:13.3f}"
    )

lines.append("")
lines.append("=== Aggregated Timing Summary (Average & Maximum MPI Rank) ===")
for key in ("vdW_energy_half", "calculate_dispersion_nonloc", "scf_env_do_scf", "CP2K"):
    for metric in ("tot_avg", "tot_max"):
        bv = [r["timings"][key][metric] for r in base_runs]
        mv = [r["timings"][key][metric] for r in mlir_runs]
        sp = statistics.median(bv) / statistics.median(mv)
        sp_mean = statistics.mean(bv) / statistics.mean(mv)
        lines.append(f"{key:28s} [{metric:7s}]")
        lines.append(f"  Base : {fmt_stats(bv)}")
        lines.append(f"  MLIR : {fmt_stats(mv)}")
        lines.append(f"  Gain : median={sp:.3f}x  mean={sp_mean:.3f}x  delta_med={statistics.median(bv)-statistics.median(mv):+.3f}s")

out_str = "\n".join(lines) + "\n"
open(out_path, "w").write(out_str)
print(out_str)
PY
