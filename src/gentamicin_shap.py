"""SHAP feature importance for one prefix-filtered HGBM condition.

Fits the benchmark's HistGradientBoosting model on each frozen fold of a
finished benchmark run and explains every held-out genome with SHAP's
TreeExplainer.  Importance is aggregated over all out-of-fold genomes, so no
fold is selected after the fact.  SHAP values are oriented so positive values
push the prediction towards the configured positive class (e.g. Resistant or
motile).

Generates both pooled out-of-fold plots (top 10 and top 20 bar + beeswarm,
including a paper-style top-10 beeswarm ordered by max |SHAP|) and a best-fold
comparison table.

Examples:

    # Gentamicin resistance, prefix ACATG + suffix 6 (total k = 11):
    PYTHONPATH=src .venv/bin/python src/gentamicin_shap.py \
      --run results/reviewer_benchmark_all_jaccard_096_2026_12_05 \
      --genomes data/dataset_2/genomes \
      --labels data/dataset_2/metadata_ecoli_gentamicin.csv \
      --phenotype gentamicin_resistance --prefix ACATG --total-k 11 \
      --output results/shap_gentamicin_ACATG_k11

    # Motility (Bacformer), prefix ACATG + suffix 6, tracking ACATGAAAAAA:
    PYTHONPATH=src python src/gentamicin_shap.py \
      --run /path/to/primary_096.XXXXXX \
      --phenotype motility --prefix ACATG --total-k 11 \
      --track-kmers ACATGAAAAAA ACATGACTATG \
      --jobs 2 --threads 2 --output /path/to/shap_motility_ACATG_k11

    # Re-render plots from an existing SHAP output directory without refitting:
    PYTHONPATH=src .venv/bin/python src/gentamicin_shap.py \
      --plot-only --output results/shap_gentamicin_ATG_k11
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embeddings.sparse_kmer_counts import (  # noqa: E402
    build_sparse_kmer_counts,
    decode_kmer,
    encode_kmer,
    load_sparse_kmer_counts,
)
from reviewer_benchmark import (  # noqa: E402
    _SelectedSequences,
    _model_parameters,
    _new_classifier,
    _open_sequence_source,
    _read_table,
    _resolve_class,
    _validate_unique_labels,
)
from utilities.benchmark_design import read_split_manifest  # noqa: E402


def _load_inputs(args: argparse.Namespace):
    config = json.loads((args.run / "resolved_run_manifest.json").read_text())
    phenotype = next(p for p in config["phenotypes"] if p["name"] == args.phenotype)
    dataset_name = phenotype["dataset"]
    dataset = dict(config["datasets"][dataset_name])
    if args.genomes:
        dataset["input"] = str(args.genomes)
    if args.labels:
        dataset["labels"] = str(args.labels)

    sequences = _open_sequence_source(dataset)
    id_column, label_column = dataset["id_column"], phenotype["label_column"]
    labels = _read_table(dataset["labels"], dataset.get("label_separator", ","))
    labels = labels[[id_column, label_column]].dropna().copy()
    labels[id_column] = labels[id_column].astype(str)
    labels = _validate_unique_labels(labels, id_column, label_column)

    split = read_split_manifest(args.run / "split_manifest.csv")
    split["genome_id"] = split["genome_id"].astype(str)
    split = split[split["dataset"].astype(str) == dataset_name]

    labelled, in_split = set(labels[id_column]), set(split["genome_id"])
    ids = [genome_id for genome_id in sequences if genome_id in labelled and genome_id in in_split]
    y = labels.set_index(id_column)[label_column].loc[ids].to_numpy()
    folds = split.set_index("genome_id")["fold_id"].loc[ids].to_numpy()
    positive = _resolve_class(phenotype["positive_class"], set(y))
    return config, dataset_name, dataset["input"], _SelectedSequences(sequences, ids), ids, y, folds, positive


def _features(args, dataset_name: str, genomes, ids):
    args.output.mkdir(parents=True, exist_ok=True)
    cached = sorted(args.output.glob(f"*_total_k_{args.total_k}_prefix_{args.prefix}_*.npz"))
    if cached:
        features = load_sparse_kmer_counts(cached[0])
        if features.genome_ids != ids:
            raise ValueError(f"Cached matrix {cached[0]} has a different genome order")
        print(f"Loaded cached matrix {cached[0].name}", flush=True)
        return features, cached[0]
    print(f"Counting {args.prefix} + {args.total_k - len(args.prefix)}-mers in {len(ids)} genomes", flush=True)
    started = time.time()
    features = build_sparse_kmer_counts(
        genomes, total_k=args.total_k, prefix=args.prefix, normalization="frequency",
        reverse_complement=False, workers=args.workers,
    )
    saved = features.save(args.output, dataset=dataset_name)
    print(f"Counted in {time.time() - started:.0f} s; matrix {features.matrix.shape}", flush=True)
    return features, saved


def _fit_fold(matrix_path: str, fold, folds, y, parameters, positive, threads: int):
    """Fit and explain one fold in its own process; returns arrays only."""
    import shap
    from sklearn.metrics import balanced_accuracy_score
    from threadpoolctl import threadpool_limits

    started = time.time()
    with threadpool_limits(limits=threads):
        dense = load_sparse_kmer_counts(Path(matrix_path)).matrix.toarray()
        train, test = folds != fold, folds == fold
        model = _new_classifier("hist_gradient_boosting", parameters).fit(dense[train], y[train])
        predicted = model.predict(dense[test])
        # Binary HGBM explains the log-odds of classes_[1]; orient towards `positive`.
        sign = 1.0 if model.classes_[1] == positive else -1.0
        values = sign * np.asarray(shap.TreeExplainer(model).shap_values(dense[test]), dtype=np.float32)
    accuracy = balanced_accuracy_score(y[test], predicted)
    print(f"Fold {fold}: balanced accuracy {accuracy:.3f}, {time.time() - started:.0f} s", flush=True)
    return fold, np.flatnonzero(test), values, predicted, accuracy


def _resolve_tracked_indices(track_kmers: list[str], prefix: str, total_k: int) -> list[int]:
    indices: list[int] = []
    suffix_length = total_k - len(prefix)
    for raw in track_kmers:
        kmer = raw.strip().upper()
        if not kmer:
            continue
        if len(kmer) != total_k or not kmer.startswith(prefix):
            print(f"Warning: --track-kmers entry {kmer!r} does not match prefix {prefix} + suffix {suffix_length}; skipping")
            continue
        idx = int(encode_kmer(kmer[len(prefix):]))
        if idx not in indices:
            indices.append(idx)
    return indices


def _plot_all(
    output: Path,
    summary: pd.DataFrame,
    per_fold: pd.DataFrame,
    oof_values: np.ndarray,
    oof_features: np.ndarray,
    oof_kmers: list[str],
    *,
    prefix: str,
    total_k: int,
    positive: str,
    phenotype: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    suffix_length = total_k - len(prefix)
    n_folds = int(per_fold["fold_id"].nunique())
    kmer_to_col = {k: idx for idx, k in enumerate(oof_kmers)}
    summary_by_idx = summary.set_index("feature_index") if "feature_index" in summary.columns else summary
    fold_pivot = per_fold.pivot(index="feature_index", columns="fold_id", values="mean_abs_shap")

    # 1. Bar plots (top 10 paper-style and top 20 detailed), ordered by mean |SHAP|.
    for top_n, figsize in ((10, (6.5, 4.2)), (20, (7.0, 6.0))):
        top = summary_by_idx.head(top_n)
        fold_values = fold_pivot.loc[top.index]
        figure, axis = plt.subplots(figsize=figsize)
        positions = np.arange(len(top))[::-1]
        axis.barh(positions, top["mean_abs_shap"], color="#4C72B0")
        for column in fold_values:
            axis.scatter(fold_values[column], positions, color="0.2", s=10, zorder=3)
        axis.set_yticks(
            positions,
            [f"{kmer} ({n}/{n_folds})" for kmer, n in zip(top["kmer"], top["folds_in_top10"])],
            fontfamily="monospace",
            fontsize=8.5 if top_n == 10 else 8,
        )
        axis.set_xlabel("Mean |SHAP| over all out-of-fold genomes (points: individual folds)")
        axis.set_title(
            f"{phenotype}: top {top_n} k-mers, prefix {prefix} + suffix {suffix_length}\n"
            f"(n/{n_folds} = folds where the k-mer is in that fold's top 10)",
            fontsize=10,
        )
        figure.tight_layout()
        figure.savefig(output / f"shap_bar_top{top_n}.png", dpi=200)
        plt.close(figure)

    # 2. Beeswarm plots ordered by mean |SHAP| (top 10 and top 20).
    for top_n in (10, 20):
        top = summary_by_idx.head(top_n)
        cols = [kmer_to_col[k] for k in top["kmer"] if k in kmer_to_col]
        names = [k for k in top["kmer"] if k in kmer_to_col]
        explanation = shap.Explanation(
            values=oof_values[:, cols],
            data=oof_features[:, cols],
            feature_names=names,
        )
        plt.figure()
        shap.plots.beeswarm(explanation, max_display=len(names), order=np.arange(len(names)), show=False)
        plt.xlabel(f"SHAP value (positive pushes towards {positive})")
        plt.title(f"{phenotype}: prefix {prefix} + suffix {suffix_length} (top {top_n} by mean |SHAP|)", fontsize=10)
        plt.gcf().savefig(output / f"shap_beeswarm_top{top_n}.png", dpi=200, bbox_inches="tight")
        plt.close("all")

    # 3. Paper-style top-10 beeswarm ordered by max |SHAP| (matching baselines.py: order=shap_values.abs.max(0)).
    max_abs = np.abs(oof_values).max(axis=0)
    order_max = np.argsort(-max_abs)[:10]
    explanation_max = shap.Explanation(
        values=oof_values[:, order_max],
        data=oof_features[:, order_max],
        feature_names=[oof_kmers[i] for i in order_max],
    )
    plt.figure()
    shap.plots.beeswarm(explanation_max, max_display=len(order_max), order=np.arange(len(order_max)), show=False)
    plt.xlabel(f"SHAP value (positive pushes towards {positive})")
    plt.title(f"{phenotype}: prefix {prefix} + suffix {suffix_length} (top 10 by max |SHAP|, paper style)", fontsize=10)
    plt.gcf().savefig(output / "shap_beeswarm_top10_paper.png", dpi=200, bbox_inches="tight")
    plt.close("all")


def _plot_only(output: Path) -> int:
    meta = json.loads((output / "shap_run.json").read_text())
    summary = pd.read_csv(output / "shap_summary.csv")
    per_fold = pd.read_parquet(output / "shap_per_fold.parquet")
    npz = np.load(output / "shap_top200_out_of_fold.npz", allow_pickle=True)
    _plot_all(
        output,
        summary,
        per_fold,
        npz["shap"],
        npz["features"],
        [str(k) for k in npz["kmers"]],
        prefix=meta["prefix"],
        total_k=int(meta["total_k"]),
        positive=str(meta["positive_class"]),
        phenotype=str(meta.get("phenotype", "gentamicin_resistance")),
    )
    print(f"Regenerated SHAP plots in {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, help="finished benchmark run (config + split manifest)")
    parser.add_argument("--genomes", type=Path, help="override the run's genome directory")
    parser.add_argument("--labels", type=Path, help="override the run's label file")
    parser.add_argument("--phenotype", default="gentamicin_resistance")
    parser.add_argument("--prefix", default="ATG")
    parser.add_argument("--total-k", type=int, default=11)
    parser.add_argument("--workers", type=int, default=4, help="processes for k-mer counting")
    parser.add_argument("--jobs", type=int, default=5, help="folds fitted in parallel processes")
    parser.add_argument("--threads", type=int, default=0,
                        help="threads per fold (0: available cores / jobs)")
    parser.add_argument("--track-kmers", nargs="*", default=[],
                        help="specific k-mers to always include in out-of-fold SHAP exports")
    parser.add_argument("--plot-only", action="store_true",
                        help="regenerate plots from an existing --output directory without refitting")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.plot_only:
        return _plot_only(args.output)
    if not args.run:
        parser.error("--run is required unless --plot-only is set")
    args.prefix = args.prefix.upper()

    import os
    from concurrent.futures import ProcessPoolExecutor

    import shap

    config, dataset_name, genome_source, genomes, ids, y, folds, positive = _load_inputs(args)
    features, matrix_path = _features(args, dataset_name, genomes, ids)
    suffix_length = args.total_k - len(args.prefix)
    n_features = features.matrix.shape[1]
    parameters = _model_parameters(config, "hist_gradient_boosting")

    fold_ids = sorted(np.unique(folds))
    jobs = max(1, min(args.jobs, len(fold_ids)))
    threads = args.threads or max(1, (os.cpu_count() or 1) // jobs)
    print(f"Fitting {len(fold_ids)} folds: {jobs} parallel processes x {threads} threads", flush=True)
    if jobs == 1:
        results = [
            _fit_fold(str(matrix_path), fold, folds, y, parameters, positive, threads)
            for fold in fold_ids
        ]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(
                _fit_fold, *zip(*[(str(matrix_path), fold, folds, y, parameters, positive, threads)
                                  for fold in fold_ids])
            ))

    per_fold_rows, oof_rows, kept = [], [], {}
    for fold, test_rows, values, predicted, accuracy in sorted(results, key=lambda r: r[0]):
        test = np.zeros(len(ids), dtype=bool)
        test[test_rows] = True
        abs_values = np.abs(values)
        per_fold_rows.append(pd.DataFrame({
            "fold_id": fold,
            "feature_index": np.arange(n_features),
            "mean_abs_shap": abs_values.mean(axis=0),
            "max_abs_shap": abs_values.max(axis=0),
            "sum_abs_shap": abs_values.sum(axis=0),
            "mean_shap": values.mean(axis=0),
            "n_test": int(test.sum()),
            "balanced_accuracy": accuracy,
        }))
        kept[fold] = (np.flatnonzero(test), values)
        oof_rows.append(pd.DataFrame({
            "genome_id": np.asarray(ids)[test],
            "fold_id": fold,
            "label": y[test],
            "predicted": predicted,
        }))

    per_fold = pd.concat(per_fold_rows, ignore_index=True)
    n_total = len(ids)
    summary = per_fold.groupby("feature_index").agg(
        mean_abs_shap=("sum_abs_shap", lambda s: s.sum() / n_total),  # over all OOF genomes
        max_abs_shap=("max_abs_shap", "max"),
        fold_mean_abs_sd=("mean_abs_shap", "std"),
        mean_shap=("mean_shap", "mean"),
    )
    per_fold["fold_rank"] = per_fold.groupby("fold_id")["mean_abs_shap"].rank(ascending=False, method="first")
    for top in (10, 20):
        summary[f"folds_in_top{top}"] = per_fold[per_fold["fold_rank"] <= top].groupby("feature_index").size()
    summary = summary.fillna({"folds_in_top10": 0, "folds_in_top20": 0}).astype({"folds_in_top10": int, "folds_in_top20": int})
    summary = summary.sort_values("mean_abs_shap", ascending=False)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    summary.insert(1, "kmer", [args.prefix + decode_kmer(int(i), suffix_length) for i in summary.index])
    total_abs_shap = summary["mean_abs_shap"].sum()
    summary["share_of_total_abs_shap"] = summary["mean_abs_shap"] / total_abs_shap if total_abs_shap else 0.0

    # Keep top 200 by mean |SHAP|, plus top 50 by max |SHAP|, plus any tracked k-mers.
    top_mean = list(summary.index[:200])
    top_max = list(summary.sort_values("max_abs_shap", ascending=False).index[:50])
    tracked = _resolve_tracked_indices(args.track_kmers, args.prefix, args.total_k)
    keep_index = np.array(list(dict.fromkeys([*top_mean, *top_max, *tracked])), dtype=int)

    # Extract only the kept columns from the sparse matrix (avoids 4+ GB dense allocation).
    sub_features = features.matrix[:, keep_index].toarray()
    is_positive = y == positive
    present = sub_features > 0
    summary.loc[keep_index, "present_in_positive"] = present[is_positive].mean(axis=0)
    summary.loc[keep_index, "present_in_negative"] = present[~is_positive].mean(axis=0)
    oof_values = np.zeros((n_total, len(keep_index)), dtype=np.float32)
    for rows, values in kept.values():
        oof_values[rows] = values[:, keep_index]
    correlations = [
        pd.Series(sub_features[:, j]).corr(pd.Series(oof_values[:, j]), method="spearman")
        for j in range(len(keep_index))
    ]
    summary.loc[keep_index, "value_shap_spearman"] = correlations

    # Record best-fold top 20 (by mean |SHAP|) for direct comparison with the paper.
    fold_ba = per_fold.groupby("fold_id")["balanced_accuracy"].first()
    best_fold = fold_ba.idxmax()
    best_fold_df = (
        per_fold[per_fold["fold_id"] == best_fold]
        .sort_values("mean_abs_shap", ascending=False)
        .head(20)
        .copy()
    )
    best_fold_df.insert(1, "kmer", [args.prefix + decode_kmer(int(i), suffix_length) for i in best_fold_df["feature_index"]])
    best_fold_df.to_csv(args.output / "best_fold_top20.csv", index=False)

    if tracked:
        summary.loc[tracked].reset_index().to_csv(args.output / "tracked_kmers.csv", index=False)

    kept_kmers = [str(summary.loc[i, "kmer"]) for i in keep_index]
    summary.reset_index().to_csv(args.output / "shap_summary.csv", index=False)
    per_fold.to_parquet(args.output / "shap_per_fold.parquet", index=False)
    pd.concat(oof_rows).to_csv(args.output / "out_of_fold_predictions.csv", index=False)
    np.savez_compressed(
        args.output / "shap_top200_out_of_fold.npz",
        shap=oof_values,
        features=sub_features,
        genome_ids=np.asarray(ids),
        labels=y,
        kmers=np.asarray(kept_kmers),
    )
    (args.output / "shap_run.json").write_text(json.dumps({
        "run": str(args.run.resolve()),
        "dataset": dataset_name,
        "phenotype": args.phenotype,
        "genomes": str(genome_source),
        "prefix": args.prefix,
        "total_k": args.total_k,
        "positive_class": str(positive),
        "hgbm_parameters": parameters,
        "shap_version": shap.__version__,
        "n_genomes": n_total,
        "best_fold": int(best_fold) if isinstance(best_fold, (int, np.integer)) else str(best_fold),
        "fold_balanced_accuracy": fold_ba.round(4).to_dict(),
    }, indent=2, default=str) + "\n")
    _plot_all(
        args.output,
        summary,
        per_fold,
        oof_values,
        sub_features,
        kept_kmers,
        prefix=args.prefix,
        total_k=args.total_k,
        positive=str(positive),
        phenotype=args.phenotype,
    )
    print(summary.head(20).to_string())
    if tracked:
        print("\nTracked k-mers:")
        print(summary.loc[tracked].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
