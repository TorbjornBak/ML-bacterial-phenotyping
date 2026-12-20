import shutil
from pathlib import Path

import pandas as pd
import pytest

import map_motility_kmers
from gentamicin_shap import _resolve_tracked_indices


def test_resolve_tracked_indices_filters_prefix_and_length():
    indices = _resolve_tracked_indices(["ACATGAAAAAA", "ACATGACTATG", "ATGCCCCCCCC"], "ACATG", 11)
    assert len(indices) == 2
    assert indices[0] == 0  # AAAAAA -> 0


def test_map_motility_kmers_end_to_end_on_synthetic_parquet(tmp_path: Path):
    # Create synthetic genomes in Parquet matching the Bacformer schema:
    # 12 motile (AT-rich, carrying ACATGAAAAAA) and 12 non-motile (GC-rich, without it).
    at_flank = "ATATTAATTAA" * 60
    gc_flank = "GCGCCGGCGCC" * 60
    rows = []
    label_rows = []
    for i in range(12):
        gid = f"GCF_motile_{i:02d}"
        seq = f"{at_flank}ACATGAAAAAA{at_flank}"
        rows.append({"genome_name": gid, "dna_sequence": [seq]})
        label_rows.append({
            "genome_name": gid,
            "madin_categorical_motility_binary": "yes",
            "madin_categorical_gram_stain": "positive",
        })
    for i in range(12):
        gid = f"GCF_nonmot_{i:02d}"
        seq = f"{gc_flank}GCGCGCGCGCG{gc_flank}"
        rows.append({"genome_name": gid, "dna_sequence": [seq]})
        label_rows.append({
            "genome_name": gid,
            "madin_categorical_motility_binary": "no",
            "madin_categorical_gram_stain": "negative",
        })

    parquet_dir = tmp_path / "dna"
    parquet_dir.mkdir()
    pd.DataFrame(rows).to_parquet(parquet_dir / "train-00000.parquet", index=False)
    labels_path = tmp_path / "labels.csv"
    pd.DataFrame(label_rows).to_csv(labels_path, index=False)
    out_dir = tmp_path / "mapping_out"

    exit_code = map_motility_kmers.main([
        "--genomes", str(parquet_dir),
        "--labels", str(labels_path),
        "--extra-kmers", "ACATGAAAAAA",
        "--representatives", "4",
        "--output", str(out_dir),
        *([] if shutil.which("prodigal") else ["--skip-prodigal"]),
    ])
    assert exit_code == 0

    prevalence = pd.read_csv(out_dir / "kmer_prevalence_by_motility.csv")
    row = prevalence.loc[prevalence["kmer"] == "ACATGAAAAAA"].iloc[0]
    assert row["frac_positive_present"] == pytest.approx(1.0)
    assert row["frac_negative_present"] == pytest.approx(0.0)
    assert row["total_fwd_hits"] == 12
    assert row["distinct_30bp_contexts"] == 1
    assert row["top_context_share"] == pytest.approx(1.0)
    assert row["gc_spearman_rho"] < -0.5

    strata = pd.read_csv(out_dir / "kmer_by_phenotype_strata.csv")
    assert set(strata["value"]) == {"positive", "negative"}
    assert (out_dir / "motility_kmer_mapping_summary.md").exists()
