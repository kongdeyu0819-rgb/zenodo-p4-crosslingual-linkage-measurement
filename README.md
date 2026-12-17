# P4 reproducibility package (pre-deposition draft)

Companion to the JAMIA submission "AI-Augmented Measurement from Heterogeneous
Global Health Administrative Data: A Unified Framework for Cross-Lingual Entity
Linkage, Text-Derived Variables, and Error Propagation into Causal Estimates".

## Contents
- `tables/`: de-identified gold-standard annotation tables for G1 (entity linkage),
  G2 (implementation start point) and G3 (HS-code use), both annotators plus the
  adjudication log. Annotator identities are replaced by "annotator A/B".
- `pipeline/`: fixed-configuration analysis pipeline (config, modules, SAP), and
  all derived result tables. No source regulator lists are included.
- `scripts/`: bootstrap confidence-interval script and word-count script.
- `SHA256_MANIFEST.csv`: SHA-256 and byte size for every file in this package.

## Source-data access
The WHO prequalification / registration lists and the Chinese NMPA registration
annex are NOT redistributed here. They must be obtained from their respective
custodians; only derived, de-identified annotation units are provided.

## Reproduce
1. Verify every file against `SHA256_MANIFEST.csv`.
2. Read `pipeline/README.md` and `pipeline/SAP.md` for the config and run order.
3. Bootstrap intervals: `scripts/bootstrap_ci_2026-12-09.py`
   (1000 replicates, seed 20261128, resampling unit = annotation unit).

## Status
This is a local draft prepared 2026-12-17. DOI and deposition metadata are added
only after a Zenodo deposit is actually published with an authorised token.
