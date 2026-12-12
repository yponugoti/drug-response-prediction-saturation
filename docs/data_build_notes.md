# Data build notes (Mihir Pakalapati)

How the final 132-drug dataset was built (report Sec. II-A to II-C).

1. Matching: DepMap 24Q4 expression and GDSC2 release 8.5 LN_IC50 were linked
   through COSMIC IDs in Model.csv. COSMIC IDs mapping to more than one DepMap
   model were dropped instead of guessed.
2. Duplicates and missing data: repeated screens of the same drug and cell line
   were averaged. If a drug name had several DRUG_IDs, we kept the ID with the
   most matched cell lines. Missing responses were left out (no imputation).
3. Eligibility: 270 drug names had at least 300 matched cell lines. A drug was
   kept only if every PUTATIVE_TARGET mapped to an HGNC gene in the expression
   data. 132 were kept, 138 excluded (37 had no listed target). Reasons are in
   data/final/drug_manifest.csv and data/final/target_mapping_review.csv.
4. Manual target overrides: HER2->ERBB2, BCL-XL->BCL2L1, MEK1/MEK2->MAP2K1/MAP2K2.
5. Gene panel: 978 LINCS L1000 landmarks + 88 mapped target genes = 1,066 genes
   (data/final/gene_panel.csv). Chosen from gene lists only, not from expression
   or response values, so there is no test leakage.
6. Splits: one 5-fold KFold per drug (shuffled, seed 0), saved in
   data/final/drugs/<label>.npz and reused by every model.
