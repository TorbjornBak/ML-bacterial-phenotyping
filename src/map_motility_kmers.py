"""Map top motility SHAP k-mers (including ACATGAAAAAA) to genomic features.

Designed for the Bacformer motility dataset (Parquet shards or FASTA) without
relying on BLAST.  For each target k-mer (top N from ``--shap-dir`` plus any
``--extra-kmers`` such as ``ACATGAAAAAA``):

1. Streams every labelled genome to count exact occurrences on the counted
   (forward) strand and on the reverse complement, together with genome length,
   GC content, independent-base expected counts, and +-30 bp sequence context
   diversity (distinguishing a single conserved gene from a genome-wide motif).
2. Tests motility enrichment overall, within 5% GC-content strata, and across
   trait metadata in ``labels.csv`` (Gram stain, cell shape, sporulation,
   motility type, metabolism).
3. Runs Prodigal (``-p meta``) on +-2 kb flanks of sampled occurrences to
   classify hits as coding (same/opposite strand, reading frame, N-terminal
   start-codon overlap, translated amino-acid motif, relative CDS position) or
   intergenic (distance to nearest downstream start codon).  Optionally maps
   coordinates directly against RefSeq GFF3 files if ``--gff-dir`` is supplied.

Example:

    PYTHONPATH=src python src/map_motility_kmers.py \
      --shap-dir results/shap_motility_ACATG_k11 \
      --genomes /path/to/bacbench-phenotypic-traits-dna \
      --labels /path/to/labels.csv \
      --extra-kmers ACATGAAAAAA ACATGACTATG \
      --top 20
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reviewer_benchmark import _open_sequence_source, _read_table  # noqa: E402

FLANK = 2000
CONTEXT = 30
STRATA_COLUMNS = (
    "madin_categorical_gram_stain",
    "madin_categorical_cell_shape",
    "madin_categorical_sporulation",
    "madin_categorical_motility_type",
    "madin_categorical_metabolism",
)
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def translate_dna(sequence: str) -> str:
    aa = []
    for i in range(0, len(sequence) - 2, 3):
        aa.append(CODON_TABLE.get(sequence[i : i + 3], "X"))
    return "".join(aa)


def _read_fasta_records(path: Path) -> list[tuple[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    records, name, parts = [], None, []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(parts).upper()))
                name, parts = line[1:].split()[0], []
            else:
                parts.append(line.strip())
    if name is not None:
        records.append((name, "".join(parts).upper()))
    return records


def _expected_kmer_count(kmer: str, base_counts: dict[str, int], valid_windows: int) -> float:
    total = sum(base_counts.values())
    if total == 0 or valid_windows <= 0:
        return 0.0
    prob = 1.0
    for base in kmer:
        prob *= base_counts.get(base, 0) / total
    return prob * valid_windows


def _classify_hit_with_prodigal(
    flank: str,
    kmer: str,
    kmer_start: int,
    workdir: Path,
) -> dict[str, Any]:
    """Run Prodigal (-p meta) on a +-2 kb flank and classify the k-mer's locus."""
    nucleotide = workdir / "flank.fna"
    proteins = workdir / "flank.faa"
    genes = workdir / "flank.gff"
    nucleotide.write_text(f">flank\n{flank}\n")
    subprocess.run(
        ["prodigal", "-p", "meta", "-i", str(nucleotide), "-a", str(proteins),
         "-o", str(genes), "-f", "gff", "-q"],
        check=True,
        capture_output=True,
    )
    protein_by_id = {name.split("_")[-1]: seq for name, seq in _read_fasta_records(proteins)}
    kmer_len = len(kmer)
    kmer_end = kmer_start + kmer_len

    cds_list: list[tuple[int, int, str, str, str]] = []
    for line in genes.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < 9:
            continue
        start, end, strand, attrs = int(fields[3]) - 1, int(fields[4]), fields[6], fields[8]
        gene_id = attrs.split(";")[0].split("_")[-1]
        cds_list.append((start, end, strand, gene_id, attrs))

    # Check if the k-mer overlaps any predicted CDS.
    for start, end, strand, gene_id, attrs in cds_list:
        if start < kmer_end and kmer_start < end:
            cds_len = end - start
            partial = "partial=00" not in attrs
            if strand == "+":
                frame = (kmer_start - start) % 3
                rel_pos = (kmer_start - start) / max(cds_len, 1)
                atg_offset = kmer.find("ATG")
                atg_is_start = atg_offset >= 0 and (kmer_start + atg_offset) == start
                # Extract in-frame codons covering the k-mer.
                codon_left = kmer_start - frame
                codon_right = codon_left + math.ceil((kmer_end - codon_left) / 3) * 3
                motif_dna = flank[max(start, codon_left) : min(end, codon_right)]
                translated = translate_dna(motif_dna) if len(motif_dna) >= 3 else ""
                loc_type = "cds_same_strand"
            else:
                # Reverse strand CDS: translate reverse complement from CDS 5' end (end).
                dist_from_5prime = end - kmer_end
                frame = dist_from_5prime % 3
                rel_pos = dist_from_5prime / max(cds_len, 1)
                rc_kmer = reverse_complement(kmer)
                atg_offset = rc_kmer.find("ATG")
                atg_is_start = atg_offset >= 0 and (dist_from_5prime + atg_offset) == 0
                cds_rc = reverse_complement(flank[start:end])
                rc_start = max(0, dist_from_5prime - frame)
                rc_end = min(len(cds_rc), rc_start + math.ceil((kmer_len + frame) / 3) * 3)
                translated = translate_dna(cds_rc[rc_start:rc_end]) if rc_end - rc_start >= 3 else ""
                loc_type = "cds_opposite_strand"
            return {
                "location_type": loc_type,
                "cds_start": start,
                "cds_end": end,
                "cds_strand": strand,
                "cds_length_aa": cds_len // 3 - 1,
                "kmer_frame_in_cds": int(frame),
                "kmer_atg_is_cds_start": bool(atg_is_start),
                "relative_pos_in_cds": round(float(rel_pos), 4),
                "translated_motif": translated,
                "dist_to_downstream_start": None,
                "partial_cds": partial,
                "protein": protein_by_id.get(gene_id, "").rstrip("*"),
            }

    # Otherwise intergenic: measure distance to nearest downstream start codon (either strand).
    upstream_distances: list[int] = []
    for start, end, strand, _, _ in cds_list:
        if strand == "+" and start >= kmer_end:
            upstream_distances.append(start - kmer_end)
        elif strand == "-" and end <= kmer_start:
            upstream_distances.append(kmer_start - end)
    nearest_upstream = min(upstream_distances) if upstream_distances else None
    loc_type = (
        "intergenic_promoter_100bp"
        if nearest_upstream is not None and nearest_upstream <= 100
        else "intergenic"
    )
    return {
        "location_type": loc_type,
        "cds_start": None,
        "cds_end": None,
        "cds_strand": None,
        "cds_length_aa": None,
        "kmer_frame_in_cds": None,
        "kmer_atg_is_cds_start": False,
        "relative_pos_in_cds": None,
        "translated_motif": "",
        "dist_to_downstream_start": nearest_upstream,
        "partial_cds": None,
        "protein": "",
    }


def _scan_all_genomes(
    sequences,
    genome_ids: list[str],
    kmers: list[str],
    labels_by_id: dict[str, str],
    *,
    max_flanks_per_kmer: int,
    max_hits_per_genome: int,
    focus_kmers: set[str],
):
    """Single streaming pass over genomes: counts, GC, contexts, and sampled flanks."""
    rc_map = {k: reverse_complement(k) for k in kmers}
    contexts: dict[str, Counter[str]] = defaultdict(Counter)
    genome_rows: list[dict[str, Any]] = []
    # Sampled flanks for Prodigal classification: list of dicts per k-mer.
    flank_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    # Track per-kmer per-label sampled genome counts so both classes are represented.
    sampled_per_class: dict[tuple[str, str], int] = defaultdict(int)

    for idx, genome_id in enumerate(genome_ids, 1):
        contigs = sequences[genome_id]
        label = labels_by_id[genome_id]
        total_len = 0
        count_a = count_c = count_g = count_t = 0
        fwd_counts = {k: 0 for k in kmers}
        rc_counts = {k: 0 for k in kmers}
        valid_windows = {len(k): 0 for k in kmers}

        per_genome_flanks_taken = {k: 0 for k in kmers}
        for contig_idx, raw_contig in enumerate(contigs):
            seq = str(raw_contig).upper()
            seq_len = len(seq)
            total_len += seq_len
            count_a += seq.count("A")
            count_c += seq.count("C")
            count_g += seq.count("G")
            count_t += seq.count("T")
            for k_len in valid_windows:
                if seq_len >= k_len:
                    valid_windows[k_len] += seq_len - k_len + 1

            for kmer in kmers:
                k_len = len(kmer)
                rc = rc_map[kmer]
                start = seq.find(kmer)
                while start >= 0:
                    fwd_counts[kmer] += 1
                    window = seq[max(0, start - CONTEXT) : start + k_len + CONTEXT]
                    if len(contexts[kmer]) < 50_000 or window in contexts[kmer]:
                        contexts[kmer][window] += 1
                    # Collect representative flanks for Prodigal annotation.
                    cap = max_flanks_per_kmer * (3 if kmer in focus_kmers else 1)
                    per_class_cap = max(1, cap // 2)
                    hit_cap = max_hits_per_genome * (2 if kmer in focus_kmers else 1)
                    if (
                        sampled_per_class[(kmer, label)] < per_class_cap
                        and per_genome_flanks_taken[kmer] < hit_cap
                    ):
                        left = max(0, start - FLANK)
                        right = min(seq_len, start + k_len + FLANK)
                        flank_samples[kmer].append({
                            "genome_id": genome_id,
                            "label": label,
                            "contig_index": contig_idx,
                            "contig_length": seq_len,
                            "position": start,
                            "kmer_start_in_flank": start - left,
                            "flank": seq[left:right],
                        })
                        per_genome_flanks_taken[kmer] += 1
                    start = seq.find(kmer, start + 1)

                # Count reverse complement separately (not counted by forward-only model).
                if rc != kmer:
                    rc_start = seq.find(rc)
                    while rc_start >= 0:
                        rc_counts[kmer] += 1
                        rc_start = seq.find(rc, rc_start + 1)
                else:
                    rc_counts[kmer] = fwd_counts[kmer]

        for kmer in kmers:
            if per_genome_flanks_taken[kmer] > 0:
                sampled_per_class[(kmer, label)] += 1

        acgt = count_a + count_c + count_g + count_t
        gc_fraction = (count_g + count_c) / acgt if acgt else float("nan")
        base_counts = {"A": count_a, "C": count_c, "G": count_g, "T": count_t}
        row: dict[str, Any] = {
            "genome_id": genome_id,
            "label": label,
            "genome_length": total_len,
            "gc_fraction": gc_fraction,
        }
        for kmer in kmers:
            expected = _expected_kmer_count(kmer, base_counts, valid_windows[len(kmer)])
            row[f"fwd__{kmer}"] = fwd_counts[kmer]
            row[f"rc__{kmer}"] = rc_counts[kmer]
            row[f"exp__{kmer}"] = expected
        genome_rows.append(row)

        if idx % 500 == 0 or idx == len(genome_ids):
            print(f"  scanned {idx}/{len(genome_ids)} genomes", flush=True)

    return pd.DataFrame(genome_rows), contexts, flank_samples


def _df_to_markdown(df: pd.DataFrame) -> str:
    columns = [str(c) for c in df.columns]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def _write_summary_markdown(
    output: Path,
    prevalence: pd.DataFrame,
    gc_strata: pd.DataFrame,
    cds_summary: pd.DataFrame,
    focus_kmers: list[str],
    positive_class: str,
) -> None:
    lines = [
        "# Motility SHAP k-mer biological mapping",
        "",
        f"Positive class: `{positive_class}`. Mapping performed directly on genomes "
        "(composition/GC stratification + Prodigal gene/intergenic context; no BLAST).",
        "",
        "## Top and focus k-mers: prevalence, GC correlation, and context diversity",
        "",
        _df_to_markdown(prevalence),
        "",
    ]
    if not cds_summary.empty:
        lines += [
            "## Genomic locus classification (Prodigal on ±2 kb flanks)",
            "",
            _df_to_markdown(cds_summary),
            "",
        ]
    for focus in focus_kmers:
        sub_gc = gc_strata[gc_strata["kmer"] == focus] if not gc_strata.empty else pd.DataFrame()
        if not sub_gc.empty:
            lines += [
                f"## GC-stratified enrichment for `{focus}`",
                "",
                _df_to_markdown(sub_gc),
                "",
            ]
    (output / "motility_kmer_mapping_summary.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shap-dir", type=Path, help="output directory of gentamicin_shap.py")
    parser.add_argument("--genomes", type=Path, required=True, help="Parquet directory or FASTA directory")
    parser.add_argument("--file-type", default="parquet", choices=("parquet", "fasta", "fna", "fa"))
    parser.add_argument("--id-column", default="genome_name")
    parser.add_argument("--sequence-column", default="dna_sequence")
    parser.add_argument("--labels", type=Path, required=True, help="labels.csv")
    parser.add_argument("--label-column", default="madin_categorical_motility_binary")
    parser.add_argument("--positive-class", default="yes")
    parser.add_argument("--top", type=int, default=20, help="top SHAP k-mers to map")
    parser.add_argument("--extra-kmers", nargs="*", default=["ACATGAAAAAA"],
                        help="specific k-mers to map in addition to top SHAP k-mers")
    parser.add_argument("--representatives", type=int, default=20,
                        help="max representative genomes per k-mer for Prodigal locus mapping")
    parser.add_argument("--max-hits-per-genome", type=int, default=3,
                        help="max flanks per representative genome for Prodigal locus mapping")
    parser.add_argument("--skip-prodigal", action="store_true", help="skip Prodigal locus classification")
    parser.add_argument("--output", type=Path, help="output directory (default: <shap-dir>/kmer_mapping)")
    args = parser.parse_args(argv)

    if not args.shap_dir and not args.extra_kmers:
        parser.error("Provide --shap-dir and/or --extra-kmers")
    output = args.output or (args.shap_dir / "kmer_mapping")
    output.mkdir(parents=True, exist_ok=True)

    shap_summary = pd.DataFrame()
    kmers: list[str] = []
    if args.shap_dir and (args.shap_dir / "shap_summary.csv").exists():
        shap_summary = pd.read_csv(args.shap_dir / "shap_summary.csv")
        kmers.extend(shap_summary.head(args.top)["kmer"].astype(str).tolist())
    focus_kmers = [k.strip().upper() for k in args.extra_kmers if k.strip()]
    for k in focus_kmers:
        if k not in kmers:
            kmers.append(k)
    if not kmers:
        raise ValueError("No k-mers selected to map")

    labels_df = _read_table(args.labels)
    labels_df[args.id_column] = labels_df[args.id_column].astype(str)
    valid_labels = labels_df.dropna(subset=[args.label_column]).drop_duplicates(args.id_column)
    labels_by_id = dict(zip(valid_labels[args.id_column], valid_labels[args.label_column].astype(str)))

    # If --shap-dir has out_of_fold_predictions.csv, match its exact genome universe.
    if args.shap_dir and (args.shap_dir / "out_of_fold_predictions.csv").exists():
        oof = pd.read_csv(args.shap_dir / "out_of_fold_predictions.csv", dtype={"genome_id": str})
        allowed = set(oof["genome_id"])
        labels_by_id = {gid: lbl for gid, lbl in labels_by_id.items() if gid in allowed}

    dataset = {
        "input": str(args.genomes),
        "file_type": args.file_type,
        "id_column": args.id_column,
        "sequence_column": args.sequence_column,
    }
    sequences = _open_sequence_source(dataset)
    genome_ids = [gid for gid in sequences if gid in labels_by_id]
    print(f"1. Scanning {len(genome_ids)} genomes for {len(kmers)} k-mers (focus: {focus_kmers})", flush=True)

    per_genome, contexts, flank_samples = _scan_all_genomes(
        sequences,
        genome_ids,
        kmers,
        labels_by_id,
        max_flanks_per_kmer=args.representatives,
        max_hits_per_genome=args.max_hits_per_genome,
        focus_kmers=set(focus_kmers),
    )
    per_genome.to_parquet(output / "per_genome_kmer_counts.parquet", index=False)

    print("2. Computing motility enrichment, GC correlation, and metadata strata", flush=True)
    from scipy.stats import mannwhitneyu, spearmanr

    pos_mask = per_genome["label"] == str(args.positive_class)
    neg_mask = ~pos_mask
    mb = per_genome["genome_length"].clip(lower=1) / 1e6

    shap_lookup = (
        shap_summary.set_index("kmer")[["rank", "mean_abs_shap", "folds_in_top10", "value_shap_spearman"]].to_dict("index")
        if not shap_summary.empty
        else {}
    )

    prevalence_rows = []
    gc_strata_rows = []
    gc_bins = pd.cut(per_genome["gc_fraction"] * 100.0, bins=list(range(20, 85, 5)), right=False)

    for kmer in kmers:
        fwd = per_genome[f"fwd__{kmer}"].to_numpy(dtype=float)
        rc = per_genome[f"rc__{kmer}"].to_numpy(dtype=float)
        exp = per_genome[f"exp__{kmer}"].to_numpy(dtype=float)
        per_mb = fwd / mb.to_numpy(dtype=float)
        pos_vals, neg_vals = per_mb[pos_mask], per_mb[neg_mask]
        try:
            mwu_p = float(mannwhitneyu(pos_vals, neg_vals, alternative="two-sided").pvalue)
        except ValueError:
            mwu_p = float("nan")
        gc_rho = float(spearmanr(per_mb, per_genome["gc_fraction"], nan_policy="omit").statistic)

        total_hits = int(fwd.sum())
        ctx = contexts[kmer]
        top_ctx, top_ctx_n = ctx.most_common(1)[0] if ctx else ("", 0)
        obs_exp_pos = float(fwd[pos_mask].sum() / max(exp[pos_mask].sum(), 1e-9))
        obs_exp_neg = float(fwd[neg_mask].sum() / max(exp[neg_mask].sum(), 1e-9))
        shap_info = shap_lookup.get(kmer, {})
        prevalence_rows.append({
            "kmer": kmer,
            "kmer_gc_fraction": round((kmer.count("G") + kmer.count("C")) / len(kmer), 3),
            "shap_rank": shap_info.get("rank"),
            "mean_abs_shap": shap_info.get("mean_abs_shap"),
            "folds_in_top10": shap_info.get("folds_in_top10"),
            "value_shap_spearman": shap_info.get("value_shap_spearman"),
            "frac_positive_present": round(float((fwd[pos_mask] > 0).mean()), 4),
            "frac_negative_present": round(float((fwd[neg_mask] > 0).mean()), 4),
            "mean_copies_per_mb_pos": round(float(pos_vals.mean()), 3),
            "mean_copies_per_mb_neg": round(float(neg_vals.mean()), 3),
            "median_copies_pos": float(np.median(fwd[pos_mask])),
            "median_copies_neg": float(np.median(fwd[neg_mask])),
            "rc_to_fwd_ratio": round(float(rc.sum() / max(total_hits, 1)), 3),
            "obs_over_exp_pos": round(obs_exp_pos, 3),
            "obs_over_exp_neg": round(obs_exp_neg, 3),
            "gc_spearman_rho": round(gc_rho, 4),
            "mwu_pvalue": mwu_p,
            "total_fwd_hits": total_hits,
            "distinct_30bp_contexts": len(ctx),
            "top_context_share": round(top_ctx_n / max(total_hits, 1), 4),
            "top_context": top_ctx,
        })

        # GC-stratified comparison for focus k-mers and top 5.
        if kmer in focus_kmers or len(prevalence_rows) <= 5:
            tmp = pd.DataFrame({
                "gc_bin": gc_bins.astype(str),
                "is_pos": pos_mask,
                "per_mb": per_mb,
                "present": fwd > 0,
                "obs_exp": fwd / np.maximum(exp, 1e-6),
            })
            for bin_label, grp in tmp.groupby("gc_bin", observed=True):
                n_pos = int(grp["is_pos"].sum())
                n_neg = int((~grp["is_pos"]).sum())
                if n_pos < 5 or n_neg < 5:
                    continue
                pos_g = grp[grp["is_pos"]]
                neg_g = grp[~grp["is_pos"]]
                gc_strata_rows.append({
                    "kmer": kmer,
                    "gc_bin": bin_label,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "frac_pos_present": round(float(pos_g["present"].mean()), 4),
                    "frac_neg_present": round(float(neg_g["present"].mean()), 4),
                    "mean_per_mb_pos": round(float(pos_g["per_mb"].mean()), 3),
                    "mean_per_mb_neg": round(float(neg_g["per_mb"].mean()), 3),
                    "ratio_pos_to_neg": round(float(pos_g["per_mb"].mean() / max(neg_g["per_mb"].mean(), 1e-9)), 3),
                })

    prevalence_df = pd.DataFrame(prevalence_rows)
    prevalence_df.to_csv(output / "kmer_prevalence_by_motility.csv", index=False)
    gc_strata_df = pd.DataFrame(gc_strata_rows)
    gc_strata_df.to_csv(output / "kmer_gc_stratified.csv", index=False)

    # Metadata stratification (Gram stain, cell shape, sporulation, motility type, metabolism).
    meta_cols = [c for c in STRATA_COLUMNS if c in valid_labels.columns]
    meta_rows = []
    if meta_cols:
        merged = per_genome.merge(
            valid_labels[[args.id_column, *meta_cols]],
            left_on="genome_id",
            right_on=args.id_column,
            how="left",
        )
        for kmer in focus_kmers:
            per_mb_col = merged[f"fwd__{kmer}"] / (merged["genome_length"].clip(lower=1) / 1e6)
            merged["_per_mb"] = per_mb_col
            for col in meta_cols:
                for val, grp in merged.dropna(subset=[col]).groupby(col):
                    if len(grp) < 10:
                        continue
                    meta_rows.append({
                        "kmer": kmer,
                        "trait": col,
                        "value": str(val),
                        "n_genomes": len(grp),
                        "motile_rate": round(float((grp["label"] == str(args.positive_class)).mean()), 4),
                        "mean_gc": round(float(grp["gc_fraction"].mean()), 4),
                        "frac_kmer_present": round(float((grp[f"fwd__{kmer}"] > 0).mean()), 4),
                        "mean_copies_per_mb": round(float(grp["_per_mb"].mean()), 3),
                    })
    pd.DataFrame(meta_rows).to_csv(output / "kmer_by_phenotype_strata.csv", index=False)

    # Step 3: Prodigal locus classification on representative flanks.
    prodigal_available = (not args.skip_prodigal) and (shutil.which("prodigal") is not None)
    context_rows: list[dict[str, Any]] = []
    proteins: list[str] = []
    if prodigal_available:
        print("3. Classifying representative flanks with Prodigal (-p meta)", flush=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir)
            for kmer in kmers:
                samples = flank_samples.get(kmer, [])
                for sample in samples:
                    cds = _classify_hit_with_prodigal(
                        sample["flank"], kmer, sample["kmer_start_in_flank"], workdir
                    )
                    context_rows.append({
                        "kmer": kmer,
                        "genome_id": sample["genome_id"],
                        "label": sample["label"],
                        "contig_index": sample["contig_index"],
                        "contig_length": sample["contig_length"],
                        "position": sample["position"],
                        **{k: v for k, v in cds.items() if k != "protein"},
                    })
                    if cds.get("protein"):
                        proteins.append(
                            f">{kmer}_{sample['genome_id']}_c{sample['contig_index']}_p{sample['position']}_{cds['location_type']}\n"
                            f"{cds['protein']}\n"
                        )
    else:
        print("3. Skipping Prodigal locus classification (disabled or prodigal not on PATH)", flush=True)

    context_df = pd.DataFrame(context_rows)
    context_df.to_csv(output / "representative_contexts.csv", index=False)
    (output / "containing_proteins.faa").write_text("".join(proteins))

    cds_summary_rows = []
    if not context_df.empty:
        for kmer, grp in context_df.groupby("kmer", sort=False):
            n = len(grp)
            counts = grp["location_type"].value_counts()
            motifs = grp.loc[grp["translated_motif"].astype(str) != "", "translated_motif"].value_counts().head(3)
            cds_summary_rows.append({
                "kmer": kmer,
                "n_sampled_loci": n,
                "frac_cds_same_strand": round(counts.get("cds_same_strand", 0) / n, 3),
                "frac_cds_opposite_strand": round(counts.get("cds_opposite_strand", 0) / n, 3),
                "frac_intergenic_promoter_100bp": round(counts.get("intergenic_promoter_100bp", 0) / n, 3),
                "frac_intergenic_other": round(counts.get("intergenic", 0) / n, 3),
                "frac_atg_is_cds_start": round(float(grp["kmer_atg_is_cds_start"].mean()), 3),
                "median_rel_cds_pos": round(float(grp["relative_pos_in_cds"].dropna().median()), 3)
                if grp["relative_pos_in_cds"].notna().any()
                else None,
                "top_translated_motifs": "; ".join(f"{m} ({c})" for m, c in motifs.items()),
            })
    cds_summary_df = pd.DataFrame(cds_summary_rows)
    cds_summary_df.to_csv(output / "cds_position_summary.csv", index=False)

    _write_summary_markdown(
        output, prevalence_df, gc_strata_df, cds_summary_df, focus_kmers, str(args.positive_class)
    )
    (output / "mapping_run.json").write_text(json.dumps({
        "shap_dir": str(args.shap_dir) if args.shap_dir else None,
        "genomes": str(args.genomes),
        "labels": str(args.labels),
        "n_genomes_scanned": len(genome_ids),
        "kmers_mapped": kmers,
        "focus_kmers": focus_kmers,
        "prodigal_used": prodigal_available,
    }, indent=2) + "\n")
    print(f"Done. Mapping outputs written to {output}")
    print(prevalence_df[["kmer", "shap_rank", "frac_positive_present", "frac_negative_present",
                         "mean_copies_per_mb_pos", "mean_copies_per_mb_neg", "gc_spearman_rho",
                         "distinct_30bp_contexts", "top_context_share"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
