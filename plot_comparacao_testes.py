"""Generate comparable cross-validation and test plots for experiments 1–5."""

import argparse
import inspect
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_ROOT = PROJECT_ROOT / "combinacoes_de_testes"
OUTPUT_DIR = EXPERIMENTS_ROOT / "outputs"

EXPERIMENTS = (
    ("Teste 001 — PCA-5", "teste_001_pca_5", 1000),
    ("Teste 002 — PCA-200", "teste_002_pca_200", 1000),
    (
        "Teste 003 — embeddings completos",
        "teste_003_embeddings_completos_sem_pca",
        1000,
    ),
    (
        "Teste 004 — ANOVA",
        "teste_004_feature_selection_anova",
        1000,
    ),
    (
        "Teste 005 — ANOVA e comparação L2",
        "teste_005_anova_l2_vs_sem_l2",
        10000,
    ),
)

METRIC_COLUMNS = {
    "acuracia": "Acurácia",
    "precisao_macro": "Precisão",
    "recall_macro": "Recall",
    "f1_macro": "F1",
    "auc_roc_ovr_macro": "AUC-ROC",
}

PLOT_METRICS = (
    ("auc_roc_ovr_macro", "AUC-ROC OvR macro"),
    ("acuracia", "Acurácia"),
    ("f1_macro", "F1 macro"),
)


def parse_mean_std(value):
    """Parse a saved metric such as '0.9700 ± 0.0030'."""
    if pd.isna(value):
        return np.nan, np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value), np.nan

    parts = str(value).split("±", maxsplit=1)
    mean = float(parts[0].strip())
    std = float(parts[1].strip()) if len(parts) == 2 else np.nan
    return mean, std


def load_cv_table(experiment_dir):
    csv_path = experiment_dir / "outputs" / "resultados_validacao_cruzada.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing cross-validation results: {csv_path}\n"
            "Run that experiment's analysis first."
        )

    table = pd.read_csv(csv_path)
    required_columns = {"Modelo", *METRIC_COLUMNS.values()}
    missing_columns = required_columns - set(table.columns)
    if missing_columns:
        raise ValueError(
            f"{csv_path} is missing columns: {sorted(missing_columns)}"
        )

    table = table.copy()
    for metric_key, source_column in METRIC_COLUMNS.items():
        parsed = table[source_column].map(parse_mean_std)
        table[f"{metric_key}_mean"] = parsed.map(lambda values: values[0])
        table[f"{metric_key}_std"] = parsed.map(lambda values: values[1])

    best_index = table["auc_roc_ovr_macro_mean"].idxmax()
    return table, table.loc[best_index]


def describe_configuration(best_row):
    parts = [str(best_row["Modelo"])]
    if "Embeddings selecionados" in best_row.index:
        parts.append(f"k={best_row['Embeddings selecionados']}")
    if "Normalização dos embeddings" in best_row.index:
        parts.append(str(best_row["Normalização dos embeddings"]))
    if "C" in best_row.index and pd.notna(best_row["C"]):
        parts.append(f"C={float(best_row['C']):g}")
    return ", ".join(parts)


def read_labels(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing saved labels: {csv_path}")
    labels = pd.read_csv(csv_path)
    if labels.empty or labels.shape[1] == 0:
        raise ValueError(f"No labels found in {csv_path}")
    return labels.iloc[:, 0]


def build_classifier(model_name, experiment_number, best_row):
    if model_name == "Logistic Regression":
        c_value = 1.0
        if "C" in best_row.index and pd.notna(best_row["C"]):
            c_value = float(best_row["C"])

        regularization_parameter = (
            {"alpha": 1 / c_value}
            if "alpha" in inspect.signature(LogisticRegression).parameters
            else {"C": c_value}
        )
        return LogisticRegression(
            **regularization_parameter,
            max_iter=EXPERIMENTS[experiment_number - 1][2],
            random_state=42,
        )
    if model_name == "KNN":
        return KNeighborsClassifier(n_neighbors=7)
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42, max_depth=6)
    raise ValueError(f"Unknown model in CV results: {model_name!r}")


def evaluate_saved_test(experiment_dir, experiment_number, best_row):
    outputs = experiment_dir / "outputs"
    required_files = (
        "X_train_prep.csv",
        "X_test_prep.csv",
        "y_train.csv",
        "y_test.csv",
    )
    missing = [name for name in required_files if not (outputs / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing saved test artifacts in {outputs}: {', '.join(missing)}"
        )

    X_train = pd.read_csv(outputs / "X_train_prep.csv")
    X_test = pd.read_csv(outputs / "X_test_prep.csv")
    y_train = read_labels(outputs / "y_train.csv")
    y_test = read_labels(outputs / "y_test.csv")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError(f"Feature/label row counts do not match in {outputs}")

    classifier = build_classifier(
        str(best_row["Modelo"]),
        experiment_number,
        best_row,
    )
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)
    probabilities = classifier.predict_proba(X_test)

    metrics = {
        "acuracia": accuracy_score(y_test, predictions),
        "precisao_macro": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "auc_roc_ovr_macro": roc_auc_score(
            y_test,
            probabilities,
            labels=classifier.classes_,
            multi_class="ovr",
            average="macro",
        ),
    }

    classes = np.sort(y_test.unique())
    class_recall = recall_score(
        y_test,
        predictions,
        labels=classes,
        average=None,
        zero_division=0,
    )
    return metrics, y_test, pd.Series(class_recall, index=classes)


def make_summary_row(experiment_name, stage, best_row, metrics, standard_deviations):
    row = {
        "teste": experiment_name,
        "etapa": stage,
        "modelo": best_row["Modelo"],
        "k": best_row.get("Embeddings selecionados", np.nan),
        "normalizacao": best_row.get("Normalização dos embeddings", np.nan),
        "C": best_row.get("C", np.nan),
    }
    for metric in METRIC_COLUMNS:
        row[f"{metric}_media"] = metrics[metric]
        row[f"{metric}_desvio_padrao"] = standard_deviations.get(
            metric, np.nan
        )
    return row


def plot_metric_panels(summary, stage, output_path):
    stage_data = summary[summary["etapa"] == stage]
    fig, axes = plt.subplots(
        1,
        len(PLOT_METRICS),
        figsize=(17, 6),
        sharey=False,
    )
    x = np.arange(len(stage_data))
    labels = (
        "001\nPCA-5",
        "002\nPCA-200",
        "003\nEmbeddings",
        "004\nANOVA",
        "005\nL2 vs sem L2",
    )

    for ax, (metric, title) in zip(axes, PLOT_METRICS):
        means = stage_data[f"{metric}_media"].to_numpy(dtype=float)
        stds = stage_data[f"{metric}_desvio_padrao"].to_numpy(dtype=float)
        error_bars = stds if stage == "validacao_cruzada" else None
        ax.errorbar(
            x,
            means,
            yerr=error_bars,
            fmt="o-",
            capsize=4,
            linewidth=1.5,
        )
        for index, mean in enumerate(means):
            vertical_offset = 13 if index % 2 == 0 else -19
            ax.annotate(
                f"{mean:.3f}",
                (x[index], mean),
                xytext=(0, vertical_offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if vertical_offset > 0 else "top",
                fontsize=9,
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
            )
        ax.set_title(title)
        spread = stds if stage == "validacao_cruzada" else np.zeros_like(means)
        lower = max(0, np.min(means - spread) - 0.025)
        upper = min(1, np.max(means + spread) + 0.025)
        if upper - lower < 0.08:
            padding = (0.08 - (upper - lower)) / 2
            lower = max(0, lower - padding)
            upper = min(1, upper + padding)
        ax.set_ylim(lower, upper)
        ax.set_xticks(x, labels, rotation=0)
        ax.grid(axis="y", alpha=0.3)

    subtitle = (
        "Média ± desvio-padrão entre folds; valores nos pontos"
        if stage == "validacao_cruzada"
        else "Conjunto de teste; valores nos pontos"
    )
    fig.suptitle(f"Comparação dos cinco testes — {subtitle}")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_class_recall(class_recalls, output_path):
    recall_table = pd.DataFrame(class_recalls).T
    fig_width = max(14, len(recall_table.columns) * 0.28)
    fig, ax = plt.subplots(figsize=(fig_width, 5))
    sns.heatmap(
        recall_table,
        ax=ax,
        cmap="viridis",
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Recall no teste"},
    )
    ax.set_title("Recall por hotel em cada teste")
    ax.set_xlabel("Hotel")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def normalized_k_label(value):
    if pd.isna(value) or str(value).lower() == "all":
        return "all"
    return str(int(float(value)))


def plot_v5_l2_comparison(v5_table, output_path):
    logistic_rows = v5_table[
        v5_table["Modelo"] == "Logistic Regression"
    ].copy()
    logistic_rows["k_plot"] = logistic_rows["Embeddings selecionados"].map(
        normalized_k_label
    )
    best_by_group = (
        logistic_rows.sort_values("auc_roc_ovr_macro_mean")
        .drop_duplicates(
            ["Normalização dos embeddings", "k_plot"],
            keep="last",
        )
    )
    k_order = sorted(
        best_by_group["k_plot"].unique(),
        key=lambda value: (value == "all", int(value) if value != "all" else 0),
    )
    x_positions = np.arange(len(k_order))
    fig, ax = plt.subplots(figsize=(11, 6))
    auc_values = best_by_group["auc_roc_ovr_macro_mean"].dropna()
    y_min = max(0, auc_values.min() - 0.025)
    y_max = min(1, auc_values.max() + 0.025)

    for normalization in ("Sem normalização", "L2"):
        series = (
            best_by_group[best_by_group["Normalização dos embeddings"] == normalization]
            .set_index("k_plot")
            .reindex(k_order)
        )
        if series["auc_roc_ovr_macro_mean"].isna().all():
            continue
        ax.plot(
            x_positions,
            series["auc_roc_ovr_macro_mean"],
            marker="o",
            label=normalization,
        )
        for x_value, (_, row) in zip(x_positions, series.iterrows()):
            if pd.notna(row["auc_roc_ovr_macro_mean"]) and pd.notna(row["C"]):
                is_l2 = normalization == "L2"
                label_offset = (0, -34 if is_l2 else 12)
                ax.annotate(
                    f"{row['auc_roc_ovr_macro_mean']:.3f}\nC={float(row['C']):g}",
                    (x_value, row["auc_roc_ovr_macro_mean"]),
                    xytext=label_offset,
                    textcoords="offset points",
                    ha="center",
                    va="top" if is_l2 else "bottom",
                    fontsize=8,
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.85,
                    },
                )

    ax.set_xticks(x_positions, k_order)
    ax.set_xlabel("Embeddings selecionados (k)")
    ax.set_ylabel("AUC-ROC OvR média na validação cruzada")
    ax.set_ylim(y_min, y_max)
    ax.set_title(
        "Teste 005 — comparação L2 vs. sem L2\n"
        "Regressão logística; valor e melhor C por k"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for consolidated metrics and comparison plots.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    missing_v1_outputs = (
        EXPERIMENTS_ROOT / EXPERIMENTS[0][1] / "outputs"
    )
    if not missing_v1_outputs.is_dir():
        raise FileNotFoundError(
            f"v1 outputs are not available: {missing_v1_outputs}\n"
            "Run `cd combinacoes_de_testes/teste_001_pca_5 && "
            "python analise_modelagem.py` once, then rerun this plotting script."
        )

    summary_rows = []
    class_recalls = {}
    reference_y_test = None
    v5_table = None

    for experiment_number, (name, folder, _) in enumerate(EXPERIMENTS, start=1):
        experiment_dir = EXPERIMENTS_ROOT / folder
        cv_table, best_row = load_cv_table(experiment_dir)
        if experiment_number == 5:
            v5_table = cv_table

        cv_metrics = {
            metric: best_row[f"{metric}_mean"]
            for metric in METRIC_COLUMNS
        }
        cv_stds = {
            metric: best_row[f"{metric}_std"]
            for metric in METRIC_COLUMNS
        }
        summary_rows.append(
            make_summary_row(
                name,
                "validacao_cruzada",
                best_row,
                cv_metrics,
                cv_stds,
            )
        )

        test_metrics, y_test, per_class_recall = evaluate_saved_test(
            experiment_dir,
            experiment_number,
            best_row,
        )
        if reference_y_test is None:
            reference_y_test = y_test.to_numpy()
        elif not np.array_equal(reference_y_test, y_test.to_numpy()):
            raise ValueError(
                "The saved y_test labels/order differ between experiments. "
                "Use the same held-out split before comparing test metrics."
            )

        summary_rows.append(
            make_summary_row(
                name,
                "teste",
                best_row,
                test_metrics,
                {},
            )
        )
        class_recalls[name] = per_class_recall
        print(f"{name}: configuração escolhida por CV: {describe_configuration(best_row)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "metricas_consolidadas.csv", index=False)
    plot_metric_panels(
        summary,
        "validacao_cruzada",
        args.output_dir / "comparacao_validacao_cruzada.png",
    )
    plot_metric_panels(
        summary,
        "teste",
        args.output_dir / "comparacao_teste.png",
    )
    plot_class_recall(
        class_recalls,
        args.output_dir / "recall_por_hotel.png",
    )
    if v5_table is not None:
        plot_v5_l2_comparison(
            v5_table,
            args.output_dir / "teste_005_comparacao_l2.png",
        )
    print(f"Plots e métricas salvos em: {args.output_dir}")


if __name__ == "__main__":
    main()
