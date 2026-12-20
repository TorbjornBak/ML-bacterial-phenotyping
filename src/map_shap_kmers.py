"""Map top SHAP k-mers to resistance genes and to their genomic context.

Reads the output directory of ``gentamicin_shap.py`` and, for the top k-mers:

1. Exact matches in every ResFinder gene (both gene orientations).
2. Every occurrence in every genome, on the strand that was counted (the
   contig as given), with genome counts per class and the number of distinct
   +-30 bp sequence contexts the k-mer occurs in.
3. For a few representative hits: the +-2 kb flank is BLASTed against
   ResFinder, the contig is BLASTed against PlasmidFinder replicons, and
   Prodigal finds the coding sequence that contains the k-mer.  Proteins are
   written to FASTA for manual annotation (e.g. NCBI BLASTp).

Requires ``blastn``, ``makeblastdb`` and ``prodigal`` on PATH and local clones
of resfinder_db and plasmidfinder_db (bitbucket.org/genomicepidemiology).

    PYTHONPATH=src .venv/bin/python src/map_shap_kmers.py \
      --shap-dir results/shap_gentamicin_ATG_k11 --genomes data/dataset_2/genomes
"""

from __future__ import annotations

import argparse
import gzip
import io
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

FLANK = 2000
CONTEXT = 30
BLAST_COLUMNS = "qseqid sseqid pident length qstart qend sstart send slen evalue bitscore"


def reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def read_fasta(path: Path) -> list[tuple[str, str]]:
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


def genome_path(directory: Path, genome_id: str) -> Path:
    for suffix in (".fasta.gz", ".fasta", ".fna.gz", ".fna", ".fa.gz", ".fa"):
        path = directory / f"{genome_id}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(f"No FASTA for {genome_id} in {directory}")


def resfinder_matches(kmers: list[str], database: Path) -> pd.DataFrame:
    rows = []
    for fasta in sorted(database.glob("*.fsa")):
        if fasta.stem == "all":
            continue
        for gene, sequence in read_fasta(fasta):
            for kmer in kmers:
                for orientation, target in (("+", sequence), ("-", reverse_complement(sequence))):
                    position = target.find(kmer)
                    if position >= 0:
                        rows.append({"kmer": kmer, "resfinder_class": fasta.stem, "gene": gene,
                                     "gene_orientation": orientation, "position_in_gene": position,
                                     "gene_length": len(sequence)})
    return pd.DataFrame(rows, columns=["kmer", "resfinder_class", "gene", "gene_orientation",
                                       "position_in_gene", "gene_length"])


def scan_genomes(kmers, genome_ids, labels, directory: Path):
    hits, contexts = [], defaultdict(Counter)
    for number, genome_id in enumerate(genome_ids, 1):
        for contig, sequence in read_fasta(genome_path(directory, genome_id)):
            for kmer in kmers:
                start = sequence.find(kmer)
                while start >= 0:
                    hits.append({"genome_id": genome_id, "label": labels[genome_id], "kmer": kmer,
                                 "contig": contig, "contig_length": len(sequence), "position": start})
                    window = sequence[max(0, start - CONTEXT): start + len(kmer) + CONTEXT]
                    contexts[kmer][window] += 1
                    start = sequence.find(kmer, start + 1)
        if number % 100 == 0:
            print(f"  scanned {number}/{len(genome_ids)} genomes")
    return pd.DataFrame(hits), contexts


def blast(query: Path, database: Path, *extra: str) -> pd.DataFrame:
    output = subprocess.run(
        ["blastn", "-query", str(query), "-db", str(database), "-outfmt", f"6 {BLAST_COLUMNS}",
         "-evalue", "1e-20", *extra],
        check=True, capture_output=True, text=True,
    ).stdout
    return pd.read_csv(io.StringIO(output), sep="\t", names=BLAST_COLUMNS.split())


def make_database(fastas: list[Path], directory: Path, name: str) -> Path:
    combined = directory / f"{name}.fna"
    with combined.open("w") as handle:
        for fasta in fastas:
            for gene, sequence in read_fasta(fasta):
                handle.write(f">{fasta.stem}__{gene}\n{sequence}\n")
    subprocess.run(["makeblastdb", "-in", str(combined), "-dbtype", "nucl", "-out", str(directory / name)],
                   check=True, capture_output=True)
    return directory / name


def containing_cds(flank: str, kmer_start: int, kmer_length: int, workdir: Path):
    """Prodigal (metagenomic mode) on the flank; return the CDS overlapping the k-mer."""
    nucleotide, proteins, genes = workdir / "flank.fna", workdir / "flank.faa", workdir / "flank.gff"
    nucleotide.write_text(f">flank\n{flank}\n")
    subprocess.run(["prodigal", "-p", "meta", "-i", str(nucleotide), "-a", str(proteins),
                    "-o", str(genes), "-f", "gff", "-q"], check=True, capture_output=True)
    protein_by_id = {name.split("_")[-1]: sequence for name, sequence in read_fasta(proteins)}
    kmer_end = kmer_start + kmer_length  # 0-based, exclusive
    for line in genes.read_text().splitlines():
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        start, end, strand = int(fields[3]) - 1, int(fields[4]), fields[6]
        if start < kmer_end and kmer_start < end:
            gene_id = fields[8].split(";")[0].split("_")[-1]
            codon_start = start if strand == "+" else end - 3
            # Is the k-mer's ATG this CDS's start codon (forward-strand genes only)?
            return {"cds_start": start, "cds_end": end, "cds_strand": strand,
                    "cds_length_aa": (end - start) // 3 - 1,
                    "kmer_atg_is_cds_start": strand == "+" and kmer_start == codon_start,
                    "kmer_frame_in_cds": (kmer_start - start) % 3 if strand == "+" else None,
                    "partial": "partial=00" not in fields[8],
                    "protein": protein_by_id.get(gene_id, "").rstrip("*")}
    return {"cds_start": None, "cds_strand": None, "protein": ""}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shap-dir", type=Path, required=True)
    parser.add_argument("--genomes", type=Path, required=True)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--representatives", type=int, default=3)
    parser.add_argument("--resfinder", type=Path, default=Path("data/external/resfinder_db"))
    parser.add_argument("--plasmidfinder", type=Path, default=Path("data/external/plasmidfinder_db"))
    parser.add_argument("--positive-class", default="Resistant")
    args = parser.parse_args(argv)
    output = args.shap_dir / "kmer_mapping"
    output.mkdir(exist_ok=True)

    summary = pd.read_csv(args.shap_dir / "shap_summary.csv").head(args.top)
    kmers = summary["kmer"].tolist()
    predictions = pd.read_csv(args.shap_dir / "out_of_fold_predictions.csv", dtype={"genome_id": str})
    labels = predictions.set_index("genome_id")["label"].to_dict()
    genome_ids = sorted(labels)

    print("1. Exact matches in ResFinder")
    resfinder = resfinder_matches(kmers, args.resfinder)
    resfinder.to_csv(output / "resfinder_exact_matches.csv", index=False)

    print(f"2. Scanning {len(genome_ids)} genomes for {len(kmers)} k-mers")
    hits, contexts = scan_genomes(kmers, genome_ids, labels, args.genomes)
    hits.to_parquet(output / "genome_hits.parquet", index=False)
    n_class = predictions["label"].value_counts()
    per_genome = hits.groupby(["kmer", "genome_id", "label"]).size().rename("copies").reset_index()
    occurrence = per_genome.groupby(["kmer", "label"]).agg(genomes=("genome_id", "nunique"),
                                                            median_copies=("copies", "median")).unstack("label")
    occurrence.columns = [f"{stat}_{label}" for stat, label in occurrence.columns]
    for label in n_class.index:
        occurrence[f"fraction_{label}"] = occurrence.get(f"genomes_{label}", 0) / n_class[label]
    occurrence["distinct_contexts"] = [len(contexts[k]) for k in occurrence.index]
    occurrence["top_context_share"] = [
        contexts[k].most_common(1)[0][1] / sum(contexts[k].values()) if contexts[k] else None
        for k in occurrence.index
    ]

    print("3. Context of representative hits")
    context_rows, proteins = [], []
    with tempfile.TemporaryDirectory() as temporary:
        workdir = Path(temporary)
        resfinder_db = make_database(sorted(p for p in args.resfinder.glob("*.fsa") if p.stem != "all"),
                                     workdir, "resfinder")
        plasmid_db = make_database(sorted(args.plasmidfinder.glob("*.fsa")), workdir, "plasmidfinder")
        for row in summary.itertuples():
            kmer_hits = per_genome[per_genome["kmer"] == row.kmer]
            # Look where the k-mer is enriched: positive class if presence pushes towards it.
            enriched = args.positive_class if (row.value_shap_spearman or 0) >= 0 else None
            pool = kmer_hits if enriched is None else kmer_hits[kmer_hits["label"] == enriched]
            pool = (pool if len(pool) else kmer_hits).sort_values("genome_id")
            if pool.empty:
                continue
            step = max(1, len(pool) // args.representatives)
            for genome_id in pool["genome_id"].iloc[::step].head(args.representatives):
                hit = hits[(hits["kmer"] == row.kmer) & (hits["genome_id"] == genome_id)].iloc[0]
                contig = dict(read_fasta(genome_path(args.genomes, genome_id)))[hit.contig]
                left = max(0, hit.position - FLANK)
                flank = contig[left: hit.position + len(row.kmer) + FLANK]
                query = workdir / "query.fna"
                query.write_text(f">flank\n{flank}\n")
                found = blast(query, resfinder_db, "-max_target_seqs", "5")
                kmer_start = hit.position - left
                overlapping = found[(found["qstart"] - 1 <= kmer_start) & (found["qend"] >= kmer_start + len(row.kmer))]
                best = (overlapping if len(overlapping) else found).sort_values("bitscore", ascending=False).head(1)
                query.write_text(f">contig\n{contig}\n")
                replicons = blast(query, plasmid_db, "-perc_identity", "90")
                cds = containing_cds(flank, kmer_start, len(row.kmer), workdir)
                context_rows.append({
                    "rank": row.rank, "kmer": row.kmer, "genome_id": genome_id, "label": hit.label,
                    "contig": hit.contig, "contig_length": hit.contig_length, "position": hit.position,
                    "resfinder_best_hit": best["sseqid"].iloc[0] if len(best) else None,
                    "resfinder_identity": best["pident"].iloc[0] if len(best) else None,
                    "kmer_inside_resfinder_hit": bool(len(overlapping)),
                    "plasmid_replicons_on_contig": ";".join(sorted(set(replicons["sseqid"]))) or None,
                    **{key: value for key, value in cds.items() if key != "protein"},
                })
                if cds.get("protein"):
                    proteins.append(f">rank{row.rank}_{row.kmer}_{genome_id}_{hit.contig}\n{cds['protein']}\n")

    context = pd.DataFrame(context_rows)
    context.to_csv(output / "representative_contexts.csv", index=False)
    (output / "containing_proteins.faa").write_text("".join(proteins))

    genes = resfinder.groupby("kmer")["gene"].apply(lambda g: ";".join(sorted(set(g)))).rename("resfinder_exact")
    nearby = context.groupby("kmer").agg(
        resfinder_context=("resfinder_best_hit", lambda s: ";".join(sorted(set(s.dropna()))) or None),
        inside_resfinder_gene=("kmer_inside_resfinder_hit", "mean"),
        on_replicon_contig=("plasmid_replicons_on_contig", lambda s: s.notna().mean()),
        atg_is_cds_start=("kmer_atg_is_cds_start", "mean"),
    ) if len(context) else pd.DataFrame()
    table = (summary.set_index("kmer")[["rank", "mean_abs_shap", "folds_in_top10", "value_shap_spearman"]]
             .join(occurrence).join(genes).join(nearby).reset_index())
    table.to_csv(output / "top_kmers_annotated.csv", index=False)
    print(table.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
