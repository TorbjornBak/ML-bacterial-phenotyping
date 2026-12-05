#!/usr/bin/env bash
# Paired LightGBM (sparse) vs sklearn HGBM (dense) comparison on cached matrices.
# Run inside tmux from the cluster checkout root with the Python environment active.
# Usage: bash shell_scripts/submit_lightgbm_comparison.sh /path/to/primary_096.XXXXXX
#
# Reuses the frozen config, splits and cached k-mer matrices of a completed run.
# Nothing is recounted (--reuse-features); a missing cache fails the task early.
#   Tier B: k=12, 1 prefix per prefix length (2, 4, 5)   HGBM + LightGBM + logistic regression
#   Tier A: k=10, 3 prefixes per prefix length            HGBM + LightGBM + logistic regression
#   Tier C: full k=8                                      LightGBM + logistic regression
# HGBM is not rerun at prefix length 2: with 65k (k=10) to 1M (k=12) dense columns it
# takes ~10 h or exceeds the 12 h limit.  LightGBM and logistic regression still run
# there, and LightGBM accuracy is paired with original HGBM results where they exist.
# HGBM and logistic-regression reruns go to models/<model>_warm, so the original
# (cold-cache) results stay untouched and all three models are measured warm.
# One array task per condition runs its models one after another (logistic regression,
# LightGBM, HGBM), so each condition's paired timings come from the same node even
# though the partition mixes hardware generations.  A failed model does not stop the
# others; the task then exits non-zero.
# Set COMPARISON_MAX_RUNNING to change how many tasks run at once (default 10).
# Set COMPARISON_PARTITION to choose the partition (default cpu); empty means any.
# Set COMPARISON_DRY_RUN=1 to only write and print the task list.
# Conditions whose primary logistic-regression task is unfinished (so no cached
# matrix yet) are skipped and reported.  Rerun this script later to queue them.
# Matrices are saved atomically, so running primary tasks cannot expose partial files.
# Set COMPARISON_ALLOW_COLD=1 to recount k-mers where no cached matrix exists;
# stage_peak_rss_bytes still separates fitting memory from counting memory.
set -euo pipefail

run=${1:?Usage: submit_lightgbm_comparison.sh /path/to/primary_096.XXXXXX}
max_running=${COMPARISON_MAX_RUNNING:-10}
partition=${COMPARISON_PARTITION-cpu}
partition_args=()
if [[ -n "$partition" ]]; then
  partition_args=(--partition="$partition")
fi
REVIEWER_RUN=$(cd "$run" && pwd)
REVIEWER_PYTHON=$(command -v python)
export REVIEWER_RUN REVIEWER_PYTHON

# All models single-threaded, as in the primary benchmark.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

for required in resolved_run_manifest.json conditions.csv split_manifest.csv; do
  if [[ ! -s "$REVIEWER_RUN/$required" ]]; then
    printf 'Missing %s\n' "$REVIEWER_RUN/$required" >&2
    exit 1
  fi
done
"$REVIEWER_PYTHON" -c "import lightgbm, psutil" || {
  printf 'Install lightgbm and psutil in this environment first.\n' >&2
  exit 1
}

tasks=$(mktemp "$REVIEWER_RUN/comparison_tasks.XXXXXX")
export REVIEWER_TASKS=$tasks
"$REVIEWER_PYTHON" - "$REVIEWER_RUN" "${COMPARISON_ALLOW_COLD:-}" > "$tasks" <<'PY'
import sys
from pathlib import Path

import pandas as pd

run = Path(sys.argv[1])
allow_cold = bool(sys.argv[2])
cold = 0
waiting = []
conditions = pd.read_csv(run / "conditions.csv").reset_index(names="index")
phenotypes = ("gentamicin_resistance", "motility", "nitrate_to_nitrite")
conditions = conditions[conditions["phenotype"].isin(phenotypes)]
missing = set(phenotypes) - set(conditions["phenotype"])
if missing:
    raise SystemExit(f"Phenotypes absent from conditions.csv: {sorted(missing)}")


def pick(k: int, per_length: int):
    """Deterministic subset: historical prefix first, then seeded in manifest order."""
    rows = conditions[
        (conditions["total_k"] == k) & (conditions["representation"] == "prefix_filtered")
    ].copy()
    rows["historical_first"] = (rows["prefix_source"] != "historical").astype(int)
    rows = rows.sort_values(["phenotype", "prefix_length", "historical_first", "index"])
    return rows.groupby(["phenotype", "prefix_length"]).head(per_length)


# Fastest first, so a slow HGBM fit cannot starve the other models of time.
every = ("logistic_regression", "lightgbm", "hgbm")
plan = [(pick(12, 1), every, "B"), (pick(10, 3), every, "A")]
full8 = conditions[(conditions["total_k"] == 8) & (conditions["representation"] == "full")]
plan.append((full8, ("logistic_regression", "lightgbm"), "C"))
result_names = {
    "hgbm": "hist_gradient_boosting_warm",
    "lightgbm": "lightgbm",
    "logistic_regression": "logistic_regression_warm",
}

def primary_complete(directory: Path) -> bool:
    """The primary logistic-regression task writes condition.json last."""
    return (directory / "condition.json").exists()


DENSE_HGBM_MIN_PREFIX_LENGTH = 4  # shorter prefixes are too wide for dense HGBM


task_id = 0
for rows, models, tier in plan:
    for row in rows.itertuples():
        directory = run / "conditions" / row.condition_id
        if not primary_complete(directory):
            waiting.append(f"{tier}\t{row.condition_id}")
            continue
        if not any(directory.glob("*_sparse_kmers_*.npz")):
            if not allow_cold:
                raise SystemExit(
                    f"No cached matrix for {row.condition_id} in {directory}. "
                    "Set COMPARISON_ALLOW_COLD=1 to recount."
                )
            cold += 1
        todo = [
            model for model in models
            if not (model == "hgbm" and row.prefix_length < DENSE_HGBM_MIN_PREFIX_LENGTH)
            and not (directory / "models" / result_names[model] / "condition.json").exists()
        ]
        if todo:
            print(task_id, row.index, ",".join(todo), tier, row.condition_id, sep="\t")
            task_id += 1
if cold:
    print(f"{cold} conditions have no cached matrix and will be recounted.", file=sys.stderr)
if waiting:
    print(
        f"Skipped {len(waiting)} conditions whose primary tasks are unfinished "
        "(rerun this script once they complete):",
        *waiting, sep="\n  ", file=sys.stderr,
    )
PY

count=$(wc -l < "$tasks" | tr -d '[:space:]')
if (( count == 0 )); then
  rm "$tasks"
  printf 'Nothing to queue now in %s (see any skipped conditions above).\n' "$REVIEWER_RUN"
  exit 0
fi
printf 'Task list (%s conditions, partition: %s): %s\n' "$count" "${partition:-any}" "$tasks"
printf 'Model runs per tier:\n'
awk -F'\t' '{n=split($3, m, ","); for (i=1; i<=n; i++) print m[i] "\t" $4}' "$tasks" | sort | uniq -c
if [[ -n "${COMPARISON_DRY_RUN:-}" ]]; then
  exit 0
fi

status=0
job=$(sbatch --wait --parsable --export=ALL ${partition_args[@]+"${partition_args[@]}"} \
  --job-name=lgbm-vs-hgbm --array="0-$((count - 1))%$max_running" \
  --cpus-per-task=2 --mem=32G --time=16:00:00 \
  --output="$REVIEWER_RUN/comparison-%A_%a.out" \
  --error="$REVIEWER_RUN/comparison-%A_%a.err" <<'SBATCH' | tee /dev/stderr
#!/usr/bin/env bash
set -uo pipefail
IFS=$'\t' read -r _ index models _ condition < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$REVIEWER_TASKS")
printf '%s on %s: %s\n' "$condition" "$(hostname)" "$models"
failed=0
IFS=, read -r -a model_list <<< "$models"
for model in "${model_list[@]}"; do
  suffix=()
  if [[ "$model" != "lightgbm" ]]; then
    suffix=(--result-suffix warm)
  fi
  printf '[%s] starting %s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$model"
  if ! "$REVIEWER_PYTHON" src/reviewer_benchmark.py run-condition \
    --config "$REVIEWER_RUN/resolved_run_manifest.json" \
    --condition-manifest "$REVIEWER_RUN/conditions.csv" \
    --split-manifest "$REVIEWER_RUN/split_manifest.csv" \
    --condition-index "$index" --model "$model" --reuse-features --no-progress \
    ${suffix[@]+"${suffix[@]}"}; then
    printf '[%s] %s FAILED\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$model" >&2
    failed=1
  fi
done
exit "$failed"
SBATCH
) || status=$?

job_id=${job%%;*}
if [[ "$job_id" =~ ^[0-9]+$ ]]; then
  printf '%s\t%s\n' "$job_id" "$tasks" >> "$REVIEWER_RUN/comparison_array_jobs.tsv"
  sacct -j "$job_id" -P \
    --format=JobID,State,Elapsed,NodeList,AllocCPUS,ReqMem,MaxRSS,ExitCode \
    > "$REVIEWER_RUN/comparison-accounting-$job_id.psv" \
    || printf 'Accounting unavailable for %s. Query it later with sacct.\n' "$job_id" >&2
fi
if (( status != 0 )); then
  printf 'Job %s had failures. See %s\n' "${job_id:-unknown}" "$REVIEWER_RUN" >&2
  exit "$status"
fi
printf 'Comparison complete. Results under %s/conditions/*/models/\n' "$REVIEWER_RUN"
