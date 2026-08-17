# Type-2 AGN redshift analysis reconstruction

This project reconstructs the coding workflow used for my 11th grade Science Fair Project. It uses the public 255-row `XMMCTY2AGN` / VizieR `J/A+A/534/A110` catalog.

## What the original analysis did

1. Selected redshift as the prediction target.
2. Used `log_lx`, `log_l_bol`, `hardxray_bc`, `log_stellar_mass`, the U/V/J absolute magnitudes, and the derived color `U-V` as features.
3. Replaced missing values with column means.
4. Made a randomized 80/20 train/test split.
5. Fit `GaussianProcessRegressor(DotProduct() + WhiteKernel())`.
6. Evaluated predictions with MSE/RMSE and R2.
7. Drew partial-dependence plus ICE plots.
8. Fit a separate ordinary linear regression and plotted its coefficients as "feature importance."

`analysis.py` has a `paper` mode that follows those steps and a `corrected` mode that fixes the main reproducibility/statistical problems.

## Run it

```bash
cd "/Users/ryanshankar/Documents/ChatGPT/General Projects/agn-redshift-reproduction"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py --analysis both --random-state 42
```

The included `results/xmmcty2agn_clean.csv` is used automatically, so normal
reruns do not need a network connection. To force use of that file explicitly:

```bash
python analysis.py --data results/xmmcty2agn_clean.csv --analysis both
```

Outputs are written to `results/`:

- `metrics.json`: model metrics and the optimized GPR kernel
- `xmmcty2agn_clean.csv`: parsed analysis table
- `paper_gpr_predictions.png`: predicted versus observed redshift
- `paper_partial_dependence.png`: the eight PDP/ICE panels described in the paper
- `paper_linear_coefficients.csv` and `.png`: the separate linear-model coefficients

For a quick non-plotting smoke test:

```bash
python analysis.py --analysis paper --skip-plots
```

To use a previously downloaded raw VizieR TSV:

```bash
python analysis.py --data /path/to/xmmcty2agn.tsv --analysis both
```

## Why an exact numerical match is not guaranteed

The paper does not state the random seed. A randomized 80/20 split on only 255 rows can noticeably change MSE, R2, and coefficients. Its text also calls a value `RMSE = 0.05`, while the embedded coefficient figure reports `MSE = 0.09` and `R2 = 0.66`; those are different quantities.

The paper includes U magnitude, V magnitude, and `U-V` simultaneously. Since `U-V = U - V`, those three columns are exactly collinear. Individual linear-regression coefficients are therefore not uniquely interpretable and may change across splits or numerical-library versions. The `corrected` mode keeps `U-V` but removes U and V, performs imputation inside each fold (preventing leakage), scales inputs and target, and reports five-fold cross-validation rather than one favorable split.

Finally, HEASARC documents that 15 unphysical bolometric-luminosity values in the original CDS/VizieR table were converted to nulls along with their bolometric corrections. The loader applies that same correction before mean imputation.

## Interpretation caution

This is a predictive association analysis, not evidence that luminosity or stellar mass causes redshift. A flux-limited astronomical survey can preferentially detect more luminous objects at larger distances, so the strong `log_lx` relationship may substantially reflect selection effects. A publication-quality follow-up should model the survey selection function, report uncertainty across resamples, and avoid causal language.

## Data sources

- NASA HEASARC catalog documentation: <https://heasarc.gsfc.nasa.gov/W3Browse/all/xmmcty2agn.html>
- VizieR table used by the script: <https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=J%2FA+A%2F534%2FA110>
- Original catalog paper: Lusso et al. (2011), A&A 534, A110, DOI `10.1051/0004-6361/201117175`
