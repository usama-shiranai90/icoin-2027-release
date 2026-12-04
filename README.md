# icoin-2027-release
Research code and reproducibility materials for the ICOIN 2027 paper “Beyond Prediction: Auditing Prescription Appropriateness in Telehealth System.”

## Reproduce the paper tables

Run these commands from the repository root with Python 3.11 or later. Both scripts use the standard library.

```sh
python paper/icoin2027/scripts/prepare.py
python paper/icoin2027/scripts/check_numbers.py
```

The scripts rebuild the four tables and verify 181 numerical checks against the manuscript and supplement. [INPUTS.md](INPUTS.md) lists the aggregate and medication benchmark extracts used by the scripts. [CODE.md](CODE.md) describes the analysis code and the controlled inputs needed to rerun the original experiments.

The release contains aggregate clinical results and medication lookup outcomes. It excludes patient and clinician records, clinical notes, original database extracts, and model checkpoints. A full LaTeX build requires the figure and bibliography from the manuscript project.

Use `sha256sum -c SHA256SUMS` from a clean checkout to verify the release files.
