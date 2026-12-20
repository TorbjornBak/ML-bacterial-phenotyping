# Gentamicin resistance: SHAP feature importance (prefix ATG + suffix 8)

Run 9 Dec 2026. The paper's best gentamicin model (HGBM, prefix ATG, suffix 8 → 11-mers),
refitted on the reviewer benchmark's frozen folds, with SHAP values pooled over all folds.

## Setup

| | |
|---|---|
| Genomes | 962 *E. coli* (BV-BRC), `data/dataset_2/genomes` |
| Representation | prefix ATG + suffix 8 (total k = 11), frequency-normalised, forward strand, 65,536 features |
| Model | sklearn HistGradientBoosting, same settings as the benchmark (learning rate 0.01, L2 1e-3, max_features 0.9, class-balanced, 100 iterations, seed 20260901) |
| Folds | the 5 grouped folds of `results/reviewer_benchmark_all_jaccard_096_2026_12_05/split_manifest.csv` (whole-genome Jaccard ≥ 0.96 clusters) |
| SHAP | TreeExplainer (shap 0.54.1) on each fold's held-out genomes; positive = pushes towards Resistant |
| Aggregation | mean \|SHAP\| over all 962 out-of-fold genomes; no fold is selected |

Balanced accuracy per fold: 0.915, 0.875, 0.876, 0.896, 0.929 (mean 0.90, as in the paper).

## Top k-mers (prefix ATG + suffix 8)

![Mean |SHAP| (top 10, paper style)](figures/gentamicin_shap_bar_top10_ATG_k11.png)

![Beeswarm (top 10 by max |SHAP|, paper style)](figures/gentamicin_shap_beeswarm_top10_paper_ATG_k11.png)

![Mean |SHAP| (top 20)](figures/gentamicin_shap_bar_ATG_k11.png)

![Beeswarm (top 20)](figures/gentamicin_shap_beeswarm_ATG_k11.png)

| Rank | k-mer | Share of total \|SHAP\| | Folds in top 10 | Genomes with k-mer: resistant / susceptible | Location |
|---|---|---|---|---|---|
| 1 | ATGCATCGGGG | 33 % | 5/5 | 43 % / 5 % | inside **aac(3)-II** |
| 2 | ATGCTTGGAAG | 31 % | 5/5 | 51 % / 4 % | inside **aac(3)-II** |
| 3 | ATGGTGCATGC | 6 % | 5/5 | 50 % / 6 % | inside **aac(3)-II** |
| 4 | ATGTGCTTAGT | 3 % | 4/5 | 38 % / 33 % | exact match to aadA10; in the genomes next to sul1 (class 1 integron) |
| 6 | ATGGGGACCGT | 0.8 % | 2/5 | 54 % / 25 % | neighbouring gene on the aac(3)-IIa contig |
| 7 | ATGTGCCCTGG | 0.7 % | 3/5 | 18 % / 1.5 % | neighbouring gene on the aac(3)-IIa contig |
| 19 | ATGCTTCCTAG | 0.4 % | 1/5 | 6 % / 3 % | inside cmlA (chloramphenicol) |

Full table (top 20): `docs/tables/gentamicin_shap_top20_annotated.csv`.
Representative genome contexts: `docs/tables/gentamicin_shap_representative_contexts.csv`.

## Findings

- **The three most important k-mers lie inside aac(3)-II**, the aminoglycoside
  3-N-acetyltransferase family that is the classic cause of gentamicin resistance in *E. coli*.
  Together they account for about 70 % of the model's total |SHAP|, are in the top 10 of every
  fold, and are 8–12 times more common in resistant than in susceptible genomes.
  Evidence is twofold: an exact match to ResFinder aac(3)-IIa/IIc/IId/IIe, and, in the genomes,
  the ±2 kb flank matching aac(3)-IIa or aac(3)-IId at 99.9–100 % identity with the k-mer inside
  the 286-aa coding sequence.
- **The model learned the resistance gene without prior knowledge**, consistent with the paper.
- **The 4th k-mer is not gentamicin-specific.** It exactly matches aadA10 (streptomycin/
  spectinomycin), but in the genomes it sits next to sul1 rather than in aadA, and is nearly as
  common in susceptible genomes. It likely marks the class 1 integron background, which
  co-occurs with resistance.
- **Ranks 6 and 7 are probably part of the mobile element carrying aac(3)-II.** They sit in a
  neighbouring gene on the opposite strand, on the same short (~2.7 kb) contigs as aac(3)-IIa.
  That gene has not been identified yet.
- **Some exact ResFinder matches are chance matches.** Ranks 14, 17 and 18 match blaOXA,
  aph(3')-VIII and cat genes but occur in 63–98 % of all genomes in both classes and have
  negligible importance. An exact match is convincing only together with enrichment in
  resistant genomes, as for ranks 1–3.

## Differences from the submitted manuscript

- The manuscript states that the **top four** k-mers map to aminoglycoside resistance genes.
  Here the top **three** do; the fourth is integron-associated (see above).
- The manuscript gives the top k-mer as `ATGCATCGGG` (10 nt). Prefix ATG + suffix 8 gives
  11-mers; the k-mer here is `ATGCATCGGGG`. Check whether the final G is missing in the paper.
- The paper used the best of 5 folds; here SHAP is pooled over all folds, which addresses
  reviewer 2's concern about best-case selection. The top k-mers are stable across folds.

## How the k-mers were mapped

1. **ResFinder exact match:** each k-mer is searched in every gene of the public ResFinder
   database (all antibiotic classes, both orientations).
2. **Genome scan:** every occurrence in the 962 genomes, on the strand the model counted,
   giving genome counts per class and the number of distinct ±30 bp contexts.
3. **Representative context** (3 genomes per k-mer from the class where it is enriched):
   the ±2 kb flank is BLASTed against ResFinder; the contig against PlasmidFinder replicons;
   Prodigal finds the coding sequence containing the k-mer.

## Caveats and open points

- For ranks 1 and 2, one of three representative genomes had the k-mer on a large contig
  outside aac(3)-II (a chance occurrence elsewhere in that genome). The fraction of *all* hits
  inside aac(3)-II has not been counted yet.
- Contigs are from short-read assemblies, so plasmid location cannot be determined; no
  replicon was found on the aac(3)-II contigs, which are too short to tell.
- The neighbouring gene of ranks 6–7 and other non-ResFinder genes are unannotated. Their
  protein sequences are in `results/shap_gentamicin_ATG_k11/kmer_mapping/containing_proteins.faa`
  (51 proteins), for BLASTp or BV-BRC annotation lookup.

## Comparison with prefix ACATG + suffix 6 (prefix length 5, k = 11)

Refitted on the exact same frozen 5 folds (`results/shap_gentamicin_ACATG_k11`, 4,096 features).
Balanced accuracy per fold: 0.692, 0.676, 0.730, 0.686, 0.661 (mean **0.69**, vs **0.90** for `ATG + 8` and 0.71 in the paper).

![Mean |SHAP| ACATG+6 (top 10, paper style)](figures/gentamicin_shap_bar_top10_ACATG_k11.png)

![Beeswarm ACATG+6 (top 10 by max |SHAP|, paper style)](figures/gentamicin_shap_beeswarm_top10_paper_ACATG_k11.png)

| Rank | k-mer | Share of total \|SHAP\| | Folds in top 10 | Genomes with k-mer: resistant / susceptible | Direction | Location |
|---|---|---|---|---|---|---|
| 1 | ACATGATACGT | 12 % | 5/5 | 6 % / 33 % | pushes towards Susceptible | chromosomal background (no ResFinder hit) |
| 2 | ACATGCAAGTC | 5 % | 5/5 | 51 % / 54 % | pushes towards Susceptible | chromosomal background (chance ResFinder exact match, not in ResFinder flank) |
| 3 | ACATGAGGTTG | 5 % | 4/5 | 24 % / 50 % | pushes towards Susceptible | chromosomal background (no ResFinder hit) |
| 10 | ACATGAGGGGC | 1.1 % | 2/5 | 25 % / 7 % | pushes towards Resistant | flanking `blaOXA-1` (MDR mobile-element cassette, outside the gene itself) |

Full table (top 20): `docs/tables/gentamicin_shap_top20_annotated_ACATG_k11.csv`.
Representative genome contexts: `docs/tables/gentamicin_shap_representative_contexts_ACATG_k11.csv`.

- **Why `ACATG + 6` drops to 0.69 balanced accuracy:** the 5-mer prefix `ACATG` occurs **zero times**
  on either strand of every `aac(3)-IIa/IIb/IIc/IId/IIe` allele in ResFinder (at 1/1,024 sampling,
  an 861 bp gene is frequently missed completely). Consequently, **0 of the top 20 k-mers lie inside
  any ResFinder resistance gene**.
- **Fallback to strain background and linked MDR elements:** unable to observe `aac(3)-II` directly,
  the model relies on susceptible-enriched lineage/background k-mers (ranks 1–3) and co-occurring
  MDR cassette flanks (`blaOXA-1` at rank 10), directly illustrating Reviewer 1's point that
  overly aggressive prefix downsampling can drop causal horizontally transferred resistance genes.

## Reproduce

```bash
# Prefix 3 (ATG + suffix 8)
PYTHONPATH=src .venv/bin/python src/gentamicin_shap.py \
  --run results/reviewer_benchmark_all_jaccard_096_2026_12_05 \
  --genomes data/dataset_2/genomes --labels data/dataset_2/metadata_ecoli_gentamicin.csv \
  --prefix ATG --total-k 11 --jobs 5 --threads 2 --output results/shap_gentamicin_ATG_k11

# Prefix 5 (ACATG + suffix 6)
PYTHONPATH=src .venv/bin/python src/gentamicin_shap.py \
  --run results/reviewer_benchmark_all_jaccard_096_2026_12_05 \
  --genomes data/dataset_2/genomes --labels data/dataset_2/metadata_ecoli_gentamicin.csv \
  --prefix ACATG --total-k 11 --jobs 5 --threads 1 --output results/shap_gentamicin_ACATG_k11

# needs blastn, makeblastdb, prodigal, and clones of
# bitbucket.org/genomicepidemiology/{resfinder_db,plasmidfinder_db} in data/external/
PYTHONPATH=src .venv/bin/python src/map_shap_kmers.py \
  --shap-dir results/shap_gentamicin_ATG_k11 --genomes data/dataset_2/genomes --top 20
PYTHONPATH=src .venv/bin/python src/map_shap_kmers.py \
  --shap-dir results/shap_gentamicin_ACATG_k11 --genomes data/dataset_2/genomes --top 20
```

Runtime on an 8-core laptop: about 1 h for the 5 folds in parallel, 5 min for the mapping.
