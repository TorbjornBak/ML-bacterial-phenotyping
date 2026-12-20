#!/usr/bin/env bash
# Compute pooled out-of-fold SHAP values and paper-style plots for the
# Bacformer motility task at both paper settings:
#   - prefix ACATG + suffix 6 (total k = 11), tracking ACATGAAAAAA and ACATGACTATG
#   - prefix ATG   + suffix 8 (total k = 11)
# and run biological genomic-context mapping (GC/composition stratification +
# Prodigal CDS/intergenic mapping; no BLAST) on ACATGAAAAAA and the top 20 k-mers.
#
# Reuses the frozen folds and dataset paths from a finished primary benchmark run.
# Usage:
#   bash shell_scripts/submit_motility_shap.sh /path/to/primary_096.XXXXXX [output_root]
#
# Environment overrides:
#   SHAP_PARTITION   Slurm partition, empty for default (default cpu)
#   SHAP_CPUS        CPUs per task                      (default 4)
#   SHAP_MEM         Memory per task                    (default 64G)
#   SHAP_TIME        Wall-time limit per task           (default 24:00:00)
#   SHAP_DRY_RUN=1   Print resolved configuration without submitting
set -euo pipefail

primary=${1:?Usage: submit_motility_shap.sh /path/to/primary_096.XXXXXX [output_root]}
PRIMARY_RUN=$(cd "$primary" && pwd)
OUT_ROOT=${2:-"$(dirname "$PRIMARY_RUN")/motility_shap_k11"}
mkdir -p "$OUT_ROOT"
OUT_ROOT=$(cd "$OUT_ROOT" && pwd)

partition=${SHAP_PARTITION-cpu}
cpus=${SHAP_CPUS:-4}
mem=${SHAP_MEM:-64G}
time_limit=${SHAP_TIME:-24:00:00}
partition_args=()
if [[ -n "$partition" ]]; then
  partition_args=(--partition="$partition")
fi

REVIEWER_PYTHON=$(command -v python)
export PRIMARY_RUN OUT_ROOT REVIEWER_PYTHON

for required in resolved_run_manifest.json split_manifest.csv; do
  if [[ ! -s "$PRIMARY_RUN/$required" ]]; then
    printf 'Primary run is missing %s\n' "$PRIMARY_RUN/$required" >&2
    exit 1
  fi
done

"$REVIEWER_PYTHON" -c "import shap, scipy, matplotlib, threadpoolctl" || {
  printf 'Install shap, scipy, matplotlib, and threadpoolctl in this environment first.\n' >&2
  exit 1
}

read -r BACFORMER_GENOMES BACFORMER_LABELS < <("$REVIEWER_PYTHON" - "$PRIMARY_RUN" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads((Path(sys.argv[1]) / "resolved_run_manifest.json").read_text())
ds = config["datasets"]["bacformer"]
print(ds["input"], ds["labels"])
PY
)
export BACFORMER_GENOMES BACFORMER_LABELS

printf 'Primary run:      %s\n' "$PRIMARY_RUN"
printf 'Output root:      %s\n' "$OUT_ROOT"
printf 'Bacformer DNA:    %s\n' "$BACFORMER_GENOMES"
printf 'Bacformer labels: %s\n' "$BACFORMER_LABELS"
printf 'Slurm allocation: partition=%s cpus=%s mem=%s time=%s\n' \
  "${partition:-default}" "$cpus" "$mem" "$time_limit"

if [[ -n "${SHAP_DRY_RUN:-}" ]]; then
  printf 'Dry run: would submit 2 array tasks (0: ACATG+6 + ACATGAAAAAA mapping; 1: ATG+8 + mapping).\n'
  exit 0
fi

# Prevent nested BLAS/OpenMP oversubscription when fitting folds in parallel.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

status=0
job=$(sbatch --wait --parsable --export=ALL ${partition_args[@]+"${partition_args[@]}"} \
  --job-name=motility-shap-k11 --array=0-1 \
  --cpus-per-task="$cpus" --mem="$mem" --time="$time_limit" \
  --output="$OUT_ROOT/motility-shap-%A_%a.out" \
  --error="$OUT_ROOT/motility-shap-%A_%a.err" <<'SBATCH' | tee /dev/stderr
#!/usr/bin/env bash
set -euo pipefail

if [[ "$SLURM_ARRAY_TASK_ID" == "0" ]]; then
  prefix="ACATG"
  jobs=4
  threads=1
  track_args=(--track-kmers ACATGAAAAAA ACATGACTATG)
  extra_map_args=(--extra-kmers ACATGAAAAAA ACATGACTATG)
else
  prefix="ATG"
  jobs=2
  threads=2
  track_args=()
  extra_map_args=(--extra-kmers)
fi

outdir="$OUT_ROOT/shap_motility_${prefix}_k11"
printf '[%s] Host=%s prefix=%s outdir=%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$(hostname)" "$prefix" "$outdir"

if [[ ! -s "$outdir/shap_summary.csv" ]]; then
  PYTHONPATH=src "$REVIEWER_PYTHON" src/gentamicin_shap.py \
    --run "$PRIMARY_RUN" \
    --phenotype motility \
    --prefix "$prefix" \
    --total-k 11 \
    --workers 4 \
    --jobs "$jobs" \
    --threads "$threads" \
    ${track_args[@]+"${track_args[@]}"} \
    --output "$outdir"
else
  printf 'Found existing %s/shap_summary.csv; regenerating plots only.\n' "$outdir"
  PYTHONPATH=src "$REVIEWER_PYTHON" src/gentamicin_shap.py --plot-only --output "$outdir"
fi

printf '[%s] Mapping top k-mers for motility (%s+suffix)\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$prefix"
PYTHONPATH=src "$REVIEWER_PYTHON" src/map_motility_kmers.py \
  --shap-dir "$outdir" \
  --genomes "$BACFORMER_GENOMES" \
  --labels "$BACFORMER_LABELS" \
  --top 20 \
  "${extra_map_args[@]}"
printf '[%s] Completed motility SHAP + mapping for %s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$prefix"
SBATCH
) || status=$?

job_id=${job%%;*}
if [[ "$job_id" =~ ^[0-9]+$ ]]; then
  sacct -j "$job_id" -P \
    --format=JobID,State,Elapsed,NodeList,AllocCPUS,ReqMem,MaxRSS,ExitCode \
    > "$OUT_ROOT/accounting-$job_id.psv" \
    || printf 'Accounting unavailable for %s. Query it later with sacct.\n' "$job_id" >&2
fi
if (( status != 0 )); then
  printf 'Motility SHAP job %s failed. See %s\n' "${job_id:-unknown}" "$OUT_ROOT" >&2
  exit "$status"
fi
printf 'Motility SHAP and k-mer mapping complete. Results: %s\n' "$OUT_ROOT"
