#!/usr/bin/env bash
# Run inside tmux from the cluster checkout root with the Python environment active.
# Usage: bash shell_scripts/submit_reviewer_096.sh [five-phenotype-config.json]
# Resume: REVIEWER_RESUME=/path/to/primary_096.XXXXXX bash shell_scripts/submit_reviewer_096.sh
# Resuming reuses the frozen config and splits, and skips completed conditions.
set -euo pipefail

source_config=${1:-configs/reviewer_benchmark.cluster.json}
resume=${REVIEWER_RESUME:-}
root=${REVIEWER_OUTPUT_ROOT:-/home/projects2/bact_pheno/reviewer_benchmark}
export REVIEWER_PYTHON REVIEWER_RUN
REVIEWER_PYTHON=$(command -v python)

# Keep native libraries single-threaded in both models and their counting workers.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ -n "$resume" ]]; then
  REVIEWER_RUN=$(cd "$resume" && pwd)
  source_config="$REVIEWER_RUN/resolved_run_manifest.json"
  for required in resolved_run_manifest.json conditions.csv split_manifest.csv; do
    if [[ ! -s "$REVIEWER_RUN/$required" ]]; then
      printf 'Cannot resume: missing %s\n' "$REVIEWER_RUN/$required" >&2
      exit 1
    fi
  done
fi

"$REVIEWER_PYTHON" - "$source_config" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
if config["clustering"].get("min_similarity") != 0.96:
    raise SystemExit("Set clustering.min_similarity to 0.96.")
if len(config["phenotypes"]) != 5:
    raise SystemExit("Use the primary config with all five phenotypes.")
for dataset in ("gentamicin", "bacformer"):
    for field in ("input", "labels"):
        path = Path(config["datasets"][dataset][field])
        if not path.is_absolute() or not path.exists():
            raise SystemExit(f"Set {dataset}.{field} to an existing absolute path: {path}")
PY

if [[ -n "$resume" ]]; then
  run=$REVIEWER_RUN
  printf 'Resuming run directory: %s\n' "$run"
else
  mkdir -p "$root"
  root=$(cd "$root" && pwd)
  REVIEWER_RUN=$(mktemp -d "$root/primary_096.XXXXXX")
  run=$REVIEWER_RUN
  printf 'Fresh run directory: %s\n' "$run"
  "$REVIEWER_PYTHON" src/reviewer_benchmark.py prepare \
    --config "$source_config" --output-dir "$run"
fi

conditions="$run/conditions.csv"
if [[ ! -s "$run/batch_jobs.tsv" ]]; then
  printf 'job_id\tk\trepresentation\tmodel\tindices\n' > "$run/batch_jobs.tsv"
fi
"$REVIEWER_PYTHON" - "$conditions" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="") as manifest:
    count = sum(1 for _ in csv.DictReader(manifest))
if count != 480:
    raise SystemExit(f"Expected 480 primary conditions, found {count}.")
PY

if [[ -z "$resume" ]]; then
sbatch --wait --parsable --export=ALL \
  --job-name=splits-primary-096 --cpus-per-task=1 --mem=32G --time=24:00:00 \
  --output="$run/prepare-splits-%j.out" --error="$run/prepare-splits-%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
exec "$REVIEWER_PYTHON" src/reviewer_benchmark.py prepare-splits \
  --config "$REVIEWER_RUN/resolved_run_manifest.json" \
  --output "$REVIEWER_RUN/split_manifest.csv"
SBATCH
fi

submit_batches() {
  local k=$1 representation=$2 model=$3
  local batches batch job job_id status

  batches=$("$REVIEWER_PYTHON" - "$conditions" "$k" "$representation" "$model" "$run" <<'PY'
import csv
import sys
from pathlib import Path

path, k, representation, model, run = sys.argv[1:]
result_dir = "models/hist_gradient_boosting" if model == "hgbm" else "."
with open(path, newline="") as manifest:
    indices = [
        str(index)
        for index, row in enumerate(csv.DictReader(manifest))
        if row["total_k"] == k and row["representation"] == representation
        # run-condition writes condition.json last, so it marks completion.
        and not (
            Path(run) / "conditions" / row["condition_id"] / result_dir / "condition.json"
        ).exists()
    ]
for start in range(0, len(indices), 10):
    print(",".join(indices[start:start + 10]))
PY
  )

  if [[ -z "$batches" ]]; then
    printf 'Nothing to run for k=%s %s %s\n' "$k" "$representation" "$model"
    return 0
  fi

  while IFS= read -r batch; do
    printf 'Submitting k=%s %s %s, indices %s\n' \
      "$k" "$representation" "$model" "$batch"
    status=0
    job=$(REVIEWER_MODEL="$model" sbatch --wait --parsable --export=ALL \
      --job-name="reviewer-$model" --array="$batch" \
      --cpus-per-task=2 --mem=32G --time=12:00:00 \
      --output="$run/benchmark-%A_%a.out" \
      --error="$run/benchmark-%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
exec "$REVIEWER_PYTHON" src/reviewer_benchmark.py run-condition \
  --config "$REVIEWER_RUN/resolved_run_manifest.json" \
  --condition-manifest "$REVIEWER_RUN/conditions.csv" \
  --split-manifest "$REVIEWER_RUN/split_manifest.csv" \
  --condition-index "$SLURM_ARRAY_TASK_ID" --model "$REVIEWER_MODEL" --workers 2
SBATCH
    ) || status=$?

    job_id=${job%%;*}
    if [[ "$job_id" =~ ^[0-9]+$ ]]; then
      printf '%s\t%s\t%s\t%s\t%s\n' \
        "$job_id" "$k" "$representation" "$model" "$batch" >> "$run/batch_jobs.tsv"
      printf 'Collecting Slurm accounting for %s\n' "$job_id"
      if ! sacct -j "$job_id" -P \
        --format=JobID,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode \
        > "$run/accounting-$job_id.psv"; then
        printf 'Accounting unavailable for %s. Query it later with sacct.\n' "$job_id" >&2
      fi
    fi

    if (( status != 0 )); then
      printf 'Batch %s failed or could not be submitted. See %s\n' "${job_id:-unknown}" "$run" >&2
      return "$status"
    fi
  done <<< "$batches"
}

for k in 8 10 12; do
  submit_batches "$k" prefix_filtered logistic_regression
  submit_batches "$k" prefix_filtered hgbm
  submit_batches "$k" full logistic_regression
done

printf 'All 0.96 benchmark batches completed. Results: %s\n' "$run"
