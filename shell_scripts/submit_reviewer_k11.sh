#!/usr/bin/env bash
# Run the k=11 benchmark extension (prefix 3 + suffix 8, prefix 5 + suffix 6,
# and full k=11 baseline) reusing a finished primary run's frozen splits.
#
# No LightGBM: runs logistic regression (all conditions) and sklearn HGBM
# (prefix-filtered conditions) with identical CPU/memory allocation to the
# primary run (2 CPUs, 32 GB RAM, single-threaded native libraries, 2 counting
# workers) so speed and memory measurements are directly comparable.
#
# Run inside tmux from the cluster checkout root with the Python environment active.
# Usage:
#   bash shell_scripts/submit_reviewer_k11.sh /path/to/primary_096.XXXXXX
#
# Environment overrides:
#   K11_LABEL        run directory name prefix          (default k11_prefix3_prefix5)
#   K11_RESUME       existing k11 run directory to resume
#   K11_MAX_RUNNING  concurrent array tasks             (default 10)
#   K11_PARTITION    Slurm partition, empty for default (default cpu)
#   K11_TIME         Slurm wall-time limit per task     (default 24:00:00)
#   K11_DRY_RUN=1    prepare manifests and print task list without submitting
#
# Each array task runs one condition on one node:
#   - full k=11:            logistic_regression (cold counting + fitting)
#   - prefix 3+8 and 5+6:   logistic_regression (cold counting + caching + fitting),
#                           then hgbm (--reuse-features, warm dense conversion + fitting)
# Stage-specific wall/CPU time and live peak RSS (stage_peak_rss_bytes via psutil)
# separate k-mer counting from model fitting.
set -euo pipefail

primary=${1:?Usage: submit_reviewer_k11.sh /path/to/primary_096.XXXXXX}
label=${K11_LABEL:-k11_prefix3_prefix5}
resume=${K11_RESUME:-}
max_running=${K11_MAX_RUNNING:-10}
partition=${K11_PARTITION-cpu}
time_limit=${K11_TIME:-24:00:00}
partition_args=()
if [[ -n "$partition" ]]; then
  partition_args=(--partition="$partition")
fi

PRIMARY_RUN=$(cd "$primary" && pwd)
REVIEWER_PYTHON=$(command -v python)
export PRIMARY_RUN REVIEWER_PYTHON REVIEWER_RUN

# Keep native libraries single-threaded, matching submit_reviewer_096.sh.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

for required in resolved_run_manifest.json conditions.csv split_manifest.csv; do
  if [[ ! -s "$PRIMARY_RUN/$required" ]]; then
    printf 'Primary run is missing %s\n' "$PRIMARY_RUN/$required" >&2
    exit 1
  fi
done
"$REVIEWER_PYTHON" -c "import psutil" || {
  printf 'Install psutil in this environment so stage_peak_rss_bytes is recorded.\n' >&2
  exit 1
}

if [[ -n "$resume" ]]; then
  REVIEWER_RUN=$(cd "$resume" && pwd)
  for required in resolved_run_manifest.json conditions.csv split_manifest.csv; do
    if [[ ! -s "$REVIEWER_RUN/$required" ]]; then
      printf 'Cannot resume: missing %s\n' "$REVIEWER_RUN/$required" >&2
      exit 1
    fi
  done
  printf 'Resuming k=11 run: %s\n' "$REVIEWER_RUN"
else
  REVIEWER_RUN=$(mktemp -d "$(dirname "$PRIMARY_RUN")/${label}.XXXXXX")
  printf 'Fresh k=11 run: %s\n' "$REVIEWER_RUN"
  # Derive config from primary's frozen manifest so datasets, phenotypes, seeds,
  # clustering, normalization, and model hyperparameters match exactly.
  "$REVIEWER_PYTHON" - "$PRIMARY_RUN" "$REVIEWER_RUN" <<'PY'
import json
import sys
from pathlib import Path

primary, run = sys.argv[1:]
config = json.loads((Path(primary) / "resolved_run_manifest.json").read_text())
for key in (
    "condition_manifest", "prefix_manifest", "condition_manifest_sha256",
    "prefix_manifest_sha256", "code_version", "pilot", "prepared_from",
):
    config.pop(key, None)
config["total_k"] = [11]
config["prefix_lengths"] = [3, 5]
config["n_prefixes"] = 10
config["historical_prefix"] = ["ATG", "ACATG"]
config["output_dir"] = run
config["extends_run"] = primary
(Path(run) / "k11_config.json").write_text(json.dumps(config, indent=2) + "\n")
PY
  "$REVIEWER_PYTHON" src/reviewer_benchmark.py prepare \
    --config "$REVIEWER_RUN/k11_config.json" --output-dir "$REVIEWER_RUN"
  cp "$PRIMARY_RUN/split_manifest.csv" "$REVIEWER_RUN/split_manifest.csv"
fi

if ! cmp -s "$PRIMARY_RUN/split_manifest.csv" "$REVIEWER_RUN/split_manifest.csv"; then
  printf 'Split manifest differs from the primary run; folds would not be paired.\n' >&2
  exit 1
fi

tasks=$(mktemp "$REVIEWER_RUN/tasks.XXXXXX")
export REVIEWER_TASKS=$tasks
"$REVIEWER_PYTHON" - "$REVIEWER_RUN" > "$tasks" <<'PY'
import sys
from pathlib import Path

import pandas as pd

run = Path(sys.argv[1])
conditions = pd.read_csv(run / "conditions.csv").reset_index(names="index")
result_dirs = {
    "logistic_regression": Path("."),
    "hgbm": Path("models/hist_gradient_boosting"),
}
task_id = 0
for row in conditions.itertuples():
    models = ["logistic_regression"]
    if row.representation == "prefix_filtered":
        models.append("hgbm")
    directory = run / "conditions" / row.condition_id
    todo = [m for m in models if not (directory / result_dirs[m] / "condition.json").exists()]
    if todo:
        print(task_id, row.index, ",".join(todo), row.condition_id, sep="\t")
        task_id += 1
print(f"Prepared {len(conditions)} total k=11 conditions.", file=sys.stderr)
PY

count=$(wc -l < "$tasks" | tr -d '[:space:]')
if (( count == 0 )); then
  rm "$tasks"
  printf 'Nothing to run: every k=11 condition is complete in %s\n' "$REVIEWER_RUN"
  exit 0
fi

printf 'Task list (%s conditions, partition: %s, cpus: 2, mem: 32G): %s\n' \
  "$count" "${partition:-default}" "$tasks"
printf 'Model runs:\n'
cut -f3 "$tasks" | tr ',' '\n' | sort | uniq -c
if [[ -n "${K11_DRY_RUN:-}" ]]; then
  printf 'Dry run complete. Resume later with K11_RESUME=%s\n' "$REVIEWER_RUN"
  exit 0
fi

status=0
job=$(sbatch --wait --parsable --export=ALL ${partition_args[@]+"${partition_args[@]}"} \
  --job-name="reviewer-$label" --array="0-$((count - 1))%$max_running" \
  --cpus-per-task=2 --mem=32G --time="$time_limit" \
  --output="$REVIEWER_RUN/benchmark-%A_%a.out" \
  --error="$REVIEWER_RUN/benchmark-%A_%a.err" <<'SBATCH' | tee /dev/stderr
#!/usr/bin/env bash
set -uo pipefail
IFS=$'\t' read -r _ index models condition < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$REVIEWER_TASKS")
printf '%s on %s: %s\n' "$condition" "$(hostname)" "$models"
failed=0
IFS=, read -r -a model_list <<< "$models"
for model in "${model_list[@]}"; do
  extra=(--workers 2)
  if [[ "$model" != "logistic_regression" ]]; then
    extra=(--reuse-features)
  fi
  printf '[%s] starting %s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$model"
  if ! "$REVIEWER_PYTHON" src/reviewer_benchmark.py run-condition \
    --config "$REVIEWER_RUN/resolved_run_manifest.json" \
    --condition-manifest "$REVIEWER_RUN/conditions.csv" \
    --split-manifest "$REVIEWER_RUN/split_manifest.csv" \
    --condition-index "$index" --model "$model" --no-progress "${extra[@]}"; then
    printf '[%s] %s FAILED\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$model" >&2
    failed=1
  fi
done
exit "$failed"
SBATCH
) || status=$?

job_id=${job%%;*}
if [[ "$job_id" =~ ^[0-9]+$ ]]; then
  printf '%s\t%s\n' "$job_id" "$tasks" >> "$REVIEWER_RUN/array_jobs.tsv"
  sacct -j "$job_id" -P \
    --format=JobID,State,Elapsed,NodeList,AllocCPUS,ReqMem,MaxRSS,ExitCode \
    > "$REVIEWER_RUN/accounting-$job_id.psv" \
    || printf 'Accounting unavailable for %s. Query it later with sacct.\n' "$job_id" >&2
fi
if (( status != 0 )); then
  printf 'Job %s had failures. See %s\n' "${job_id:-unknown}" "$REVIEWER_RUN" >&2
  exit "$status"
fi
printf 'k=11 benchmark complete. Results: %s\n' "$REVIEWER_RUN"
