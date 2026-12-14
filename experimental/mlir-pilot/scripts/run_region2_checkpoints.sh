#!/usr/bin/env bash
# Checkpointed end-to-end CP2K MPI benchmark harness for Region 2A + 2B attribution.
# Runs all checkpoints from the SAME cp2k.psmp binary under pre-warmed FFTW wisdom,
# reporting avg/max MPI rank timings, Peak RSS, Alltoall counts, and exact numerical diffs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$PILOT_DIR/../.." && pwd -P)"

CP2K_BIN="${CP2K_BIN:-/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/build/cp2k/bin/cp2k.psmp}"
INP_SRC="${INP_SRC:-$PILOT_DIR/benchmarks/cupc_nsfull_bench.inp}"
OUT_DIR="${OUT_DIR:-$PILOT_DIR/benchmarks}"
OUT_TAG="${OUT_TAG:-slab_r4x1}"
RANKS="${RANKS:-4}"
THREADS="${THREADS:-1}"
REPS="${REPS:-3}"
WORK_DIR="${WORK_DIR:-/tmp/mlir-pilot-r2-${OUT_TAG}}"
CHECKPOINTS="${CHECKPOINTS:-CP0a_base CP0b_r1 CP1_ws CP2_b4 CP2_b8 CP3_b4_p20 CP3_b4_p24 CP3_b8_p24 CP3_b8_p24_rel}"

mkdir -p "$OUT_DIR" "$WORK_DIR"
export CP2K_DATA_DIR="$REPO_ROOT/data"
export OMP_NUM_THREADS="$THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

WISDOM_FILE="$WORK_DIR/bench_${OUT_TAG}.wisdom"
INP_FILE="$WORK_DIR/bench.inp"
cp "$INP_SRC" "$INP_FILE"
sed -i "s|__WISDOM_PATH__|$WISDOM_FILE|g" "$INP_FILE"

MPI_ARGS=(-n "$RANKS" --bind-to core --map-by "slot:PE=$THREADS")

env_for_cp() {
  case "$1" in
    CP0a_base)      echo "CP2K_MLIR_VDW=0 CP2K_VDW_PERSIST_WS=0 CP2K_VDW_PERSIST_THETAS=0 CP2K_VDW_BATCH=1 CP2K_VDW_LAYOUT=0" ;;
    CP0b_r1)        echo "CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=0 CP2K_VDW_PERSIST_THETAS=0 CP2K_VDW_BATCH=1 CP2K_VDW_LAYOUT=0" ;;
    CP1_ws)         echo "CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=1 CP2K_VDW_PERSIST_THETAS=1 CP2K_VDW_BATCH=1 CP2K_VDW_LAYOUT=0" ;;
    CP2_b4)         echo "CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=1 CP2K_VDW_PERSIST_THETAS=1 CP2K_VDW_BATCH=4 CP2K_VDW_LAYOUT=0" ;;
    CP2_b8)         echo "CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=1 CP2K_VDW_PERSIST_THETAS=1 CP2K_VDW_BATCH=8 CP2K_VDW_LAYOUT=0" ;;
    CP3_b4_p20)     echo "CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=1 CP2K_VDW_PERSIST_THETAS=1 CP2K_VDW_BATCH=4 CP2K_VDW_LAYOUT=1 CP2K_VDW_NQS_PAD=20" ;;
    CP3_b4_p24)     echo "CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=1 CP2K_VDW_PERSIST_THETAS=1 CP2K_VDW_BATCH=4 CP2K_VDW_LAYOUT=1 CP2K_VDW_NQS_PAD=24" ;;
    CP3_b8_p24)     echo "CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=1 CP2K_VDW_PERSIST_THETAS=1 CP2K_VDW_BATCH=8 CP2K_VDW_LAYOUT=1 CP2K_VDW_NQS_PAD=24" ;;
    CP3_b8_p24_rel) echo "CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=1 CP2K_VDW_PERSIST_THETAS=0 CP2K_VDW_BATCH=8 CP2K_VDW_LAYOUT=1 CP2K_VDW_NQS_PAD=24" ;;
    *) echo "Unknown checkpoint: $1" >&2; exit 1 ;;
  esac
}

# Warm FFTW wisdom for BOTH legacy 1D/2D plans and ray-tiled batched plans (b3/b4/b8)
if [[ ! -s "$WISDOM_FILE" ]]; then
  echo "=== Warmup 1/2: legacy FFTW plans ($OUT_TAG: ${RANKS}x${THREADS}T) ==="
  env CP2K_MLIR_VDW=0 mpiexec "${MPI_ARGS[@]}" "$CP2K_BIN" -i "$INP_FILE" -o "$WORK_DIR/warmup_base.out"
  echo "=== Warmup 2/2: ray-tiled batched FFTW plans ($OUT_TAG: ${RANKS}x${THREADS}T) ==="
  env CP2K_MLIR_VDW=1 CP2K_VDW_PERSIST_WS=1 CP2K_VDW_BATCH=8 CP2K_VDW_LAYOUT=1 CP2K_VDW_NQS_PAD=24 \
    mpiexec "${MPI_ARGS[@]}" "$CP2K_BIN" -i "$INP_FILE" -o "$WORK_DIR/warmup_b8.out"
fi

read -ra CP_ARR <<< "$CHECKPOINTS"
echo "=== Running $REPS interleaved repetitions across ${#CP_ARR[@]} checkpoints ($OUT_TAG: ${RANKS} MPI x ${THREADS} OMP) ==="
for ((r=1; r<=REPS; r++)); do
  # Alternate forward/reverse order across reps to cancel thermal/system drift
  if (( r % 2 == 1 )); then
    order=("${CP_ARR[@]}")
  else
    order=()
    for ((idx=${#CP_ARR[@]}-1; idx>=0; idx--)); do
      order+=("${CP_ARR[$idx]}")
    done
  fi
  for cp in "${order[@]}"; do
    env_str="$(env_for_cp "$cp")"
    outf="$WORK_DIR/run_${cp}_r${r}.out"
    rm -f "$outf"
    echo "  [rep $r/$REPS] $cp ($env_str)"
    # shellcheck disable=SC2086
    env $env_str mpiexec "${MPI_ARGS[@]}" "$CP2K_BIN" -i "$INP_FILE" -o "$outf"
  done
done

SUMMARY_TXT="$OUT_DIR/region2_${OUT_TAG}_raw.txt"
python3 - "$WORK_DIR" "$REPS" "$RANKS" "$THREADS" "$OUT_TAG" "$SUMMARY_TXT" "${CP_ARR[@]}" << 'PY'
import os, re, statistics, sys

work_dir, reps, ranks, threads, tag, out_path = (
    sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
)
cps = sys.argv[7:]

TRACKED = (
    "CP2K", "scf_env_do_scf", "calculate_dispersion_nonloc",
    "vdw_r2c_ws_ensure", "vdw_r2c_fw_1ch", "vdw_r2c_fw_batch",
    "vdW_energy_half", "vdw_r2c_bw_1ch", "vdw_r2c_bw_batch",
    "vdw_r2c_div_hpot", "get_q0_on_grid_vdw", "spline_intervals",
    "spline_intervals_backward", "transpose_xyz_to_zyx", "transpose_zyx_add_to_xyz",
    "mp_alltoall_z11v", "mp_alltoall_d11v", "mp_alltoall_i11v",
)

def parse_out(path):
    txt = open(path).read()
    e_tot = e_disp = rss_mib = None
    grid_str = ""
    m = re.search(r"ENERGY\|\s+Total FORCE_EVAL \( QS \) energy \[hartree\]\s+([-+0-9.Ee]+)", txt)
    if m: e_tot = float(m.group(1))
    m = re.search(r"Dispersion energy:\s+([-+0-9.Ee]+)", txt)
    if m: e_disp = float(m.group(1))
    m = re.search(r"MEMORY\|\s+Estimated peak process memory \[MiB\]\s+([0-9.]+)", txt)
    if m: rss_mib = float(m.group(1))
    m1 = re.search(r"PW_GRID\|\s+Bounds\s+1.*?Points:\s+(\d+)", txt)
    m2 = re.search(r"PW_GRID\|\s+Bounds\s+2.*?Points:\s+(\d+)", txt)
    m3 = re.search(r"PW_GRID\|\s+Bounds\s+3.*?Points:\s+(\d+)", txt)
    if m1 and m2 and m3:
        nx, ny, nz = int(m1.group(1)), int(m2.group(1)), int(m3.group(1))
        grid_str = f"{nx}x{ny}x{nz} ({nx*ny*nz:,} pts)"

    forces = []
    for m in re.finditer(r"^\s*FORCES\|\s+(\d+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)", txt, re.M):
        forces.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))

    timings = {}
    tm = re.search(r"T I M I N G.*?SUBROUTINE.*?\n(.*?)\n\s*-{10,}", txt, re.S)
    if tm:
        for line in tm.group(1).splitlines():
            parts = line.split()
            if len(parts) >= 7:
                name = parts[0]
                if name in TRACKED or name.startswith("mp_alltoall"):
                    timings[name] = {
                        "calls": int(parts[1]),
                        "self_avg": float(parts[3]),
                        "self_max": float(parts[4]),
                        "tot_avg": float(parts[5]),
                        "tot_max": float(parts[6]),
                    }
    return {"e_tot": e_tot, "e_disp": e_disp, "rss": rss_mib, "grid": grid_str, "forces": forces, "t": timings}

data = {cp: [parse_out(os.path.join(work_dir, f"run_{cp}_r{r}.out")) for r in range(1, reps + 1)] for cp in cps}

def med_t(cp, name, metric="tot_max"):
    vals = [r["t"][name][metric] for r in data[cp] if name in r["t"]]
    return statistics.median(vals) if vals else 0.0

def sd_t(cp, name, metric="tot_max"):
    vals = [r["t"][name][metric] for r in data[cp] if name in r["t"]]
    return statistics.stdev(vals) if len(vals) > 1 else 0.0

def calls_t(cp, name):
    r0 = data[cp][0]["t"]
    return r0[name]["calls"] if name in r0 else 0

def a2a_calls(cp):
    return sum(v["calls"] for k, v in data[cp][0]["t"].items() if k.startswith("mp_alltoall"))

def a2a_time(cp, metric="tot_max"):
    vals = []
    for r in data[cp]:
        vals.append(sum(v[metric] for k, v in r["t"].items() if k.startswith("mp_alltoall")))
    return statistics.median(vals)

lines = []
lines.append(f"# Region 2A + 2B Checkpointed CP2K MPI Benchmark ({tag}: {ranks} MPI x {threads} OMP, {reps} interleaved reps)")
lines.append(f"Grid: {data[cps[0]][0]['grid']}")
lines.append("")

base_cp = cps[0]
b0 = data[base_cp][0]
base_disp = med_t(base_cp, "calculate_dispersion_nonloc", "tot_max")
base_cp2k = med_t(base_cp, "CP2K", "tot_max")

lines.append("=== 1. Numerical Correctness vs CP0a_base (Rep 1) ===")
lines.append(f"{'Checkpoint':16s} | {'|dE_tot| (Ha)':13s} | {'|dE_disp| (Ha)':14s} | {'max|dF| (Ha/b)':14s} | {'Peak RSS (MiB)':14s}")
for cp in cps:
    r0 = data[cp][0]
    dE = abs(r0["e_tot"] - b0["e_tot"])
    dEd = abs(r0["e_disp"] - b0["e_disp"])
    max_df = 0.0
    for fb, fm in zip(b0["forces"], r0["forces"]):
        for k in (1, 2, 3):
            max_df = max(max_df, abs(fm[k] - fb[k]))
    rss = statistics.median([r["rss"] for r in data[cp] if r["rss"] is not None])
    lines.append(f"{cp:16s} | {dE:13.3e} | {dEd:14.3e} | {max_df:14.3e} | {rss:14.1f}")

lines.append("")
lines.append("=== 2. Checkpointed Attribution Summary (Median Max-Rank Timings in s, ± stdev) ===")
hdr = (f"{'Checkpoint':15s} | {'CP2K_max':13s} | {'disp_max':13s} | {'disp_avg':8s} | {'Speedup':7s} | "
       f"{'FW_max':7s} | {'vdW_E':7s} | {'BW_max':7s} | {'div_h':7s} | {'q0+sp':7s} | {'a2a_#':6s} | {'a2a_s':6s}")
lines.append(hdr)
lines.append("-" * len(hdr))
for cp in cps:
    cp2k_m = med_t(cp, "CP2K", "tot_max")
    cp2k_s = sd_t(cp, "CP2K", "tot_max")
    disp_m = med_t(cp, "calculate_dispersion_nonloc", "tot_max")
    disp_s = sd_t(cp, "calculate_dispersion_nonloc", "tot_max")
    disp_a = med_t(cp, "calculate_dispersion_nonloc", "tot_avg")
    fw_m = med_t(cp, "vdw_r2c_fw_1ch", "tot_max") + med_t(cp, "vdw_r2c_fw_batch", "tot_max")
    ve_m = med_t(cp, "vdW_energy_half", "tot_max")
    bw_m = med_t(cp, "vdw_r2c_bw_1ch", "tot_max") + med_t(cp, "vdw_r2c_bw_batch", "tot_max")
    dv_m = med_t(cp, "vdw_r2c_div_hpot", "tot_max")
    qs_m = (med_t(cp, "get_q0_on_grid_vdw", "tot_max") +
            med_t(cp, "spline_intervals", "tot_max") +
            med_t(cp, "spline_intervals_backward", "tot_max"))
    sp = base_disp / disp_m if disp_m > 0 else 0.0
    lines.append(
        f"{cp:15s} | {cp2k_m:6.3f}±{cp2k_s:5.3f} | {disp_m:6.3f}±{disp_s:5.3f} | {disp_a:8.3f} | {sp:6.3f}x | "
        f"{fw_m:7.3f} | {ve_m:7.3f} | {bw_m:7.3f} | {dv_m:7.3f} | {qs_m:7.3f} | {a2a_calls(cp):6d} | {a2a_time(cp):6.3f}"
    )

lines.append("")
lines.append("=== 3. Per-Rep Raw calculate_dispersion_nonloc [tot_max / tot_avg] & CP2K [tot_max] ===")
for cp in cps:
    dm = [r["t"]["calculate_dispersion_nonloc"]["tot_max"] for r in data[cp]]
    da = [r["t"]["calculate_dispersion_nonloc"]["tot_avg"] for r in data[cp]]
    cm = [r["t"]["CP2K"]["tot_max"] for r in data[cp]]
    lines.append(f"{cp:15s}: disp_max={dm}  disp_avg={da}  CP2K_max={cm}")

out_str = "\n".join(lines) + "\n"
open(out_path, "w").write(out_str)
print(out_str)
PY
