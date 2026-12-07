# Type 2 AGN Redshift Analysis

A reproduction of my 11th-grade science fair analysis predicting redshift from photometric and physical features in a catalog of 255 Type 2 active galactic nuclei.

## What the script compares

[`analysis.py`](analysis.py) reproduces the original mean imputation, 80/20 split, and Gaussian process fit in `paper` mode. That mode produces prediction plots, partial dependence and ICE, and a separate linear-regression coefficient chart. The original random seed was unrecorded, so this run may give different numerical results.

`corrected` mode compares results using five-fold cross-validation, with scaling and imputation fit inside each training fold. It keeps the `U-V` color and drops the individual `U` and `V` magnitudes to remove their exact linear dependence. The models estimate predictive associations in a flux-limited catalog, where survey selection can influence the observed relationship between luminosity and redshift.

## Run locally

The rerun uses the included [clean catalog](results/xmmcty2agn_clean.csv).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py --analysis both --random-state 42
```

Outputs go to `results/`. Add `--skip-plots` for a metrics-only run, or pass `--data /path/to/catalog.tsv` to use a local raw table. See the [HEASARC catalog documentation](https://heasarc.gsfc.nasa.gov/W3Browse/all/xmmcty2agn.html) and the [VizieR source](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=J%2FA+A%2F534%2FA110).
