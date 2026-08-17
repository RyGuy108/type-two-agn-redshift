"""Reconstruct the Type-2 AGN redshift analysis described in the paper."""

from __future__ import annotations

import argparse
import json
import ssl
import urllib.request
from io import BytesIO
from pathlib import Path
from urllib.error import URLError

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct, WhiteKernel
from sklearn.inspection import PartialDependenceDisplay
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = (
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv?"
    "-source=J%2FA%2BA%2F534%2FA110%2Ftable1&-out.all&-out.max=unlimited"
)
LOCAL_CATALOG = Path(__file__).resolve().parent / "results" / "xmmcty2agn_clean.csv"

PAPER_FEATURES = [
    "log_lx",
    "log_l_bol",
    "hardxray_bc",
    "log_stellar_mass",
    "abs_umag",
    "abs_vmag",
    "abs_jmag",
    "u_minus_v",
]

# U, V, and U-V are exactly collinear. This reduced set is preferable for a
# statistically interpretable rerun while retaining the paper's color index.
CORRECTED_FEATURES = [
    "log_lx",
    "log_l_bol",
    "hardxray_bc",
    "log_stellar_mass",
    "abs_jmag",
    "u_minus_v",
]


def read_catalog(source: str | Path | None = None) -> pd.DataFrame:
    """Download/read the VizieR table and apply HEASARC's documented cleanup."""
    source_path = Path(source) if source is not None else None

    # The checked-in/generated clean catalog makes ordinary reruns independent
    # of network access and macOS Python certificate-store configuration.
    if source_path is None and LOCAL_CATALOG.exists():
        return pd.read_csv(LOCAL_CATALOG)

    if source_path is not None and source_path.suffix.lower() == ".csv":
        local = pd.read_csv(source_path)
        required = {"redshift", *PAPER_FEATURES}
        missing = required.difference(local.columns)
        if missing:
            raise ValueError(
                f"Clean CSV is missing required columns: {sorted(missing)}"
            )
        return local

    if source_path is None:
        request = urllib.request.Request(
            DATA_URL, headers={"User-Agent": "agn-redshift-reproduction/1.0"}
        )
        try:
            try:
                import certifi

                context = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                context = ssl.create_default_context()
            with urllib.request.urlopen(request, timeout=60, context=context) as response:
                raw = response.read()
        except URLError as error:
            raise RuntimeError(
                "Could not download the catalog. Run `python -m pip install -r "
                "requirements.txt` to install the certificate bundle, or pass the "
                "existing local file with `--data results/xmmcty2agn_clean.csv`."
            ) from error
    else:
        raw = source_path.read_bytes()

    table = pd.read_csv(BytesIO(raw), sep="\t", comment="#", dtype=str)
    source_columns = ["zsp", "LX", "Lbol", "kbol", "logM*", "SFR", "UMAG", "VMAG", "JMAG"]
    for column in source_columns:
        table[column] = pd.to_numeric(table[column].str.strip(), errors="coerce")

    # Removes VizieR's units/ruler rows while retaining all 255 science rows.
    table = table.loc[table["zsp"].notna()].copy()

    # HEASARC documents that 15 unphysical original Lbol values (56--83) and
    # their kbol=0 partners were changed to null. VizieR retains the old Lbol.
    table.loc[table["Lbol"] > 50, "Lbol"] = np.nan
    table.loc[table["kbol"] == 0, "kbol"] = np.nan

    clean = table.rename(
        columns={
            "XID": "source_number",
            "zsp": "redshift",
            "LX": "log_lx",
            "Lbol": "log_l_bol",
            "kbol": "hardxray_bc",
            "logM*": "log_stellar_mass",
            "SFR": "sfr",
            "UMAG": "abs_umag",
            "VMAG": "abs_vmag",
            "JMAG": "abs_jmag",
            "Class": "morph_class",
        }
    )
    clean["u_minus_v"] = clean["abs_umag"] - clean["abs_vmag"]
    return clean.reset_index(drop=True)


def gpr(random_state: int, normalize_y: bool = False) -> GaussianProcessRegressor:
    kernel = DotProduct() + WhiteKernel()
    return GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=normalize_y,
        random_state=random_state,
        n_restarts_optimizer=0,
    )


def save_prediction_plot(y_true, y_pred, y_std, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.errorbar(y_true, y_pred, yerr=y_std, fmt="o", alpha=0.65, capsize=2)
    limits = [min(float(y_true.min()), float(y_pred.min())), max(float(y_true.max()), float(y_pred.max()))]
    ax.plot(limits, limits, "--", color="black", label="ideal prediction")
    ax.set(xlabel="Observed redshift", ylabel="Predicted redshift", title="GPR: predicted vs. observed redshift")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_coefficient_plot(coefficients: pd.Series, metrics: dict, output: Path) -> None:
    ordered = coefficients.sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = sns.color_palette("crest", n_colors=len(ordered))
    ordered.plot.barh(ax=ax, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Coefficient", ylabel="Feature", title="Feature importance (linear-regression coefficients)")
    for index, value in enumerate(ordered):
        ax.text(value, index, f" {value:.2f}", va="center", ha="left" if value >= 0 else "right")
    ax.text(
        0.98,
        0.04,
        f"MSE: {metrics['linear_mse']:.3f}\nR2: {metrics['linear_r2']:.3f}",
        transform=ax.transAxes,
        ha="right",
        bbox={"facecolor": "white", "edgecolor": "gray"},
    )
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_paper_reconstruction(
    data: pd.DataFrame, output_dir: Path, random_state: int, make_plots: bool
) -> dict:
    """Follow the method reported in the paper as closely as its details allow."""
    X_raw = data[PAPER_FEATURES]
    y = data["redshift"]

    # The paper says column means replaced NaNs before the randomized 80/20 split.
    X = X_raw.fillna(X_raw.mean(numeric_only=True))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )

    model = gpr(random_state=random_state, normalize_y=False)
    model.fit(X_train, y_train)
    y_pred, y_std = model.predict(X_test, return_std=True)

    linear = LinearRegression().fit(X_train, y_train)
    linear_pred = linear.predict(X_test)
    coefficients = pd.Series(linear.coef_, index=PAPER_FEATURES, name="coefficient")
    coefficients.to_csv(output_dir / "paper_linear_coefficients.csv", header=True)

    metrics = {
        "random_state": random_state,
        "n_rows": int(len(data)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "gpr_mse": float(mean_squared_error(y_test, y_pred)),
        "gpr_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "gpr_r2": float(r2_score(y_test, y_pred)),
        "linear_mse": float(mean_squared_error(y_test, linear_pred)),
        "linear_rmse": float(np.sqrt(mean_squared_error(y_test, linear_pred))),
        "linear_r2": float(r2_score(y_test, linear_pred)),
        "optimized_kernel": str(model.kernel_),
        "missing_before_imputation": {
            key: int(value) for key, value in X_raw.isna().sum().items()
        },
    }

    if make_plots:
        save_prediction_plot(y_test, y_pred, y_std, output_dir / "paper_gpr_predictions.png")
        save_coefficient_plot(coefficients, metrics, output_dir / "paper_linear_coefficients.png")
        display = PartialDependenceDisplay.from_estimator(
            model,
            X_train,
            features=PAPER_FEATURES,
            kind="both",
            subsample=100,
            random_state=random_state,
            n_cols=4,
            line_kw={"color": "tab:orange", "label": "average"},
            ice_lines_kw={"color": "tab:blue", "alpha": 0.10, "linewidth": 0.6},
        )
        display.figure_.set_size_inches(15, 7)
        display.figure_.suptitle("Paper reconstruction: partial dependence and ICE", y=1.02)
        display.figure_.tight_layout()
        display.figure_.savefig(output_dir / "paper_partial_dependence.png", dpi=180, bbox_inches="tight")
        plt.close(display.figure_)

    return metrics


def run_corrected_analysis(data: pd.DataFrame, output_dir: Path, random_state: int) -> dict:
    """Use leakage-safe preprocessing, remove exact collinearity, and report 5-fold CV."""
    X = data[CORRECTED_FEATURES]
    y = data["redshift"]
    estimator = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            (
                "model",
                TransformedTargetRegressor(
                    regressor=gpr(random_state=random_state, normalize_y=False),
                    transformer=StandardScaler(),
                ),
            ),
        ]
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring={"mse": "neg_mean_squared_error", "r2": "r2"},
        return_train_score=False,
    )
    fold_mse = -scores["test_mse"]
    result = {
        "random_state": random_state,
        "features": CORRECTED_FEATURES,
        "cv_folds": 5,
        "cv_mse_mean": float(fold_mse.mean()),
        "cv_mse_std": float(fold_mse.std(ddof=1)),
        "cv_rmse_from_mean_mse": float(np.sqrt(fold_mse.mean())),
        "cv_r2_mean": float(scores["test_r2"].mean()),
        "cv_r2_std": float(scores["test_r2"].std(ddof=1)),
        "fold_mse": fold_mse.tolist(),
        "fold_r2": scores["test_r2"].tolist(),
    }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Optional local VizieR TSV; otherwise download it")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--analysis", choices=("paper", "corrected", "both"), default="both")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = read_catalog(args.data)
    data.to_csv(args.output_dir / "xmmcty2agn_clean.csv", index=False)

    report: dict[str, dict] = {}
    if args.analysis in {"paper", "both"}:
        report["paper_reconstruction"] = run_paper_reconstruction(
            data, args.output_dir, args.random_state, not args.skip_plots
        )
    if args.analysis in {"corrected", "both"}:
        report["corrected_analysis"] = run_corrected_analysis(
            data, args.output_dir, args.random_state
        )

    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
