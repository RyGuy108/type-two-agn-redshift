# Type 2 AGN Redshift Analysis

A reproduction of my 11th-grade science fair analysis predicting redshift from photometric and physical features in a catalog of 255 Type 2 active galactic nuclei.

## What the script compares

[`analysis.py`](analysis.py) reproduces the original mean imputation, 80/20 split, and Gaussian process fit in `paper` mode. That mode produces prediction plots, partial dependence and ICE, and a separate linear-regression coefficient chart. The original random seed was unrecorded, so this run may give different numerical results.

`corrected` mode compares results using five-fold cross-validation, with scaling and imputation fit inside each training fold. It keeps the `U-V` color and drops the individual `U` and `V` magnitudes to remove their exact linear dependence. The models estimate predictive associations in a flux-limited catalog, where survey selection can influence the observed relationship between luminosity and redshift.

## See it run

Output and figures from running both modes on the included catalog with seed 42. The figures are the ones `analysis.py` writes; the numbered boxes were added on top.

![Terminal output of analysis.py with the split sizes, test scores, fitted kernel and cross-validation results marked](docs/images/agn_run.png)

1. **Split:** 255 galaxies, 204 for training and 51 held out for testing.
2. **Paper mode test scores:** R² of 0.567 for the Gaussian process and 0.579 for linear regression.
3. **Fitted kernel:** a dot-product kernel plus white noise, so the Gaussian process behaves much like a linear model with noise.
4. **Corrected features:** `abs_umag` and `abs_vmag` are dropped and `u_minus_v` is kept.
5. **Cross-validation:** mean R² of 0.61 with a standard deviation of 0.09 across five folds.

![Gaussian process predicted vs. observed redshift for the 51 test galaxies](docs/images/agn_gpr.png)

1. **Ideal line:** points on the dashed line would be exact predictions.
2. **Uncertainty:** each error bar is the model's predictive standard deviation for one test galaxy.
3. **High redshift:** the three test galaxies above z = 1.4 are all predicted too low.

![Partial dependence and ICE curves for the eight paper-mode features](docs/images/agn_pd.png)

1. **X-ray luminosity:** predicted redshift rises with `log_lx`. Thin blue lines are single galaxies and the orange line is their average.
2. **Stellar mass:** predicted redshift falls as stellar mass increases.
3. **U magnitude:** the curve is flat. U is exactly V plus U-V, both already in the model, which is why corrected mode drops it.
4. **J magnitude:** brighter (more negative) J magnitudes go with higher predicted redshift.

![Linear regression coefficients for the paper-mode features](docs/images/agn_coef.png)

1. **Largest positive:** `log_lx` (0.40).
2. **Largest negative:** `log_stellar_mass` (-0.51).
3. **Magnitudes:** U, J and V get small negative weights. The features are unscaled, so coefficient size also reflects each feature's units.
4. **Test fit:** MSE 0.058 and R² 0.579 on the held-out 20%.

To reproduce, run `python analysis.py --analysis both --random-state 42` as shown below. It writes the figures and `metrics.json` to `results/`.

## Run locally

The rerun uses the included [clean catalog](results/xmmcty2agn_clean.csv).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py --analysis both --random-state 42
```

Outputs go to `results/`. Add `--skip-plots` for a metrics-only run, or pass `--data /path/to/catalog.tsv` to use a local raw table. See the [HEASARC catalog documentation](https://heasarc.gsfc.nasa.gov/W3Browse/all/xmmcty2agn.html) and the [VizieR source](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=J%2FA+A%2F534%2FA110).
