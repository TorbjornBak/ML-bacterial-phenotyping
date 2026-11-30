#!/usr/bin/env bash
# Run inside tmux from the cluster checkout root with the Python environment active.
# Usage: bash shell_scripts/submit_reviewer_096.sh [five-phenotype-config.json]
# Resume: REVIEWER_RESUME=/path/to/primary_096.XXXXXX bash shell_scripts/submit_reviewer_096.sh
# Resuming reuses the frozen config and splits, and skips completed conditions.
# Set REVIEWER_MAX_RUNNING to change how many tasks run at once (default 10).
set -euo pipefail

source_config=${1:-configs/reviewer_benchmark.cluster.json}
resume=${REVIEWER_RESUME:-}
max_running=${REVIEWER_MAX_RUNNING:-10}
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

# One throttled array keeps the queue full: a task starts as soon as one ends.
# Array task IDs are rows of this file, since the model varies between tasks.
tasks=$(mktemp "$run/tasks.XXXXXX")
export REVIEWER_TASKS=$tasks
"$REVIEWER_PYTHON" - "$conditions" "$run" > "$tasks" <<'PY'
import csv
import sys
from pathlib import Path

path, run = sys.argv[1:]
with open(path, newline="") as manifest:
    rows = list(enumerate(csv.DictReader(manifest)))
task_id = 0
for k in ("8", "10", "12"):
    for representation, model, result_dir in (
        ("prefix_filtered", "logistic_regression", "."),
        ("prefix_filtered", "hgbm", "models/hist_gradient_boosting"),
        ("full", "logistic_regression", "."),
    ):
        selected = [
            (index, row) for index, row in rows
            if row["total_k"] == k and row["representation"] == representation
        ]
        if not selected:
            raise SystemExit(f"No conditions for k={k}, {representation}")
        for index, row in selected:
            # run-condition writes condition.json last, so it marks completion.
            result = Path(run) / "conditions" / row["condition_id"] / result_dir
            if not (result / "condition.json").exists():
                print(task_id, index, model, row["condition_id"], sep="\t")
                task_id += 1
PY

count=$(wc -l < "$tasks" | tr -d '[:space:]')
if (( count == 0 )); then
  rm "$tasks"
  printf 'Nothing to run: every condition is complete in %s\n' "$run"
  exit 0
fi

printf 'Submitting %s tasks, at most %s running at once. Task list: %s\n' \
  "$count" "$max_running" "$tasks"
status=0
job=$(sbatch --wait --parsable --export=ALL \
  --job-name=reviewer-096 --array="0-$((count - 1))%$max_running" \
  --cpus-per-task=2 --mem=32G --time=12:00:00 \
  --output="$run/benchmark-%A_%a.out" \
  --error="$run/benchmark-%A_%a.err" <<'SBATCH' | tee /dev/stderr
#!/usr/bin/env bash
set -euo pipefail
IFS=$'\t' read -r _ index model _ < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$REVIEWER_TASKS")
exec "$REVIEWER_PYTHON" src/reviewer_benchmark.py run-condition \
  --config "$REVIEWER_RUN/resolved_run_manifest.json" \
  --condition-manifest "$REVIEWER_RUN/conditions.csv" \
  --split-manifest "$REVIEWER_RUN/split_manifest.csv" \
  --condition-index "$index" --model "$model" --workers 2
SBATCH
) || status=$?

job_id=${job%%;*}
if [[ "$job_id" =~ ^[0-9]+$ ]]; then
  printf '%s\t%s\n' "$job_id" "$tasks" >> "$run/array_jobs.tsv"
  printf 'Collecting Slurm accounting for %s\n' "$job_id"
  if ! sacct -j "$job_id" -P \
    --format=JobID,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode \
    > "$run/accounting-$job_id.psv"; then
    printf 'Accounting unavailable for %s. Query it later with sacct.\n' "$job_id" >&2
  fi
fi

if (( status != 0 )); then
  printf 'Job %s had failures or could not be submitted. See %s\n' "${job_id:-unknown}" "$run" >&2
  exit "$status"
fi

printf 'All 0.96 benchmark conditions completed. Results: %s\n' "$run"
