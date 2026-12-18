"""Explore the tabular hotel image data and compare classification models."""

import argparse
import pickle
import sys
import warnings
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from preparacao_dados.download_dataset import ensure_shared_dataset


TARGET = "target_hotel_id"
EMBEDDING_PREFIX = "resnet_embedding_"
PCA_COMPONENTS = 200
SEED = 42
EXPERIMENT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "dados" / "dataset_hoteis_resnet50_2048.zip",
        help="ZIP archive containing the CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXPERIMENT_DIR / "outputs",
        help="Directory for plots, model and processed data.",
    )
    return parser.parse_args()


def load_dataset(dataset_path):
    dataset_path = ensure_shared_dataset(dataset_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset ZIP not found: {dataset_path}")

    if not zipfile.is_zipfile(dataset_path):
        raise ValueError(f"Dataset must be a ZIP archive: {dataset_path}")

    with zipfile.ZipFile(dataset_path) as archive:
        csv_members = [
            member
            for member in archive.infolist()
            if not member.is_dir()
            and member.filename.lower().endswith(".csv")
            and not Path(member.filename).name.startswith("._")
        ]
        if len(csv_members) != 1:
            raise ValueError(
                f"Expected exactly one CSV in {dataset_path}, found "
                f"{len(csv_members)}."
            )
        with archive.open(csv_members[0]) as csv_file:
            df = pd.read_csv(csv_file)

    df = df.drop(columns=["image_id"], errors="ignore")
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain the target column {TARGET!r}")
    return df


def save_plot(fig, output_dir, name):
    fig.tight_layout()
    fig.savefig(output_dir / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def explore_data(df, output_dir):
    print("Shape:", df.shape)

    missing = pd.DataFrame(
        {
            "Faltantes": df.isnull().sum(),
            "% Faltantes": (df.isnull().sum() / len(df) * 100).round(2),
        }
    )
    print("\nValores faltantes:")
    print(missing[missing["Faltantes"] > 0])
    print("\nDistribuição do target:")
    print(df[TARGET].value_counts())

    ignore_cols = [TARGET, "hotel_id_grupo"]
    features_df = df.drop(columns=ignore_cols, errors="ignore")
    embedding_cols = [
        column
        for column in features_df.columns
        if column.startswith(EMBEDDING_PREFIX)
    ]
    print("\nTipos de dados (sem embeddings):")
    print(df.drop(columns=embedding_cols).dtypes)
    numeric_cols = [
        column
        for column in features_df.select_dtypes(include=["number"]).columns
        if column not in embedding_cols
    ]
    categorical_cols = features_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    print("\nEstatísticas descritivas — numéricas:")
    print(df[numeric_cols].describe().T.round(2))
    print(f"\nColunas de embedding ResNet50: {len(embedding_cols)}")

    n_cols = min(3, len(numeric_cols))
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False
    )
    for index, column in enumerate(numeric_cols):
        ax = axes.flat[index]
        df[column].hist(ax=ax, bins=30, edgecolor="k", alpha=0.8)
        ax.set_title(f"Distribuição: {column}")
        ax.set_xlabel(column)
    for ax in axes.flat[len(numeric_cols) :]:
        ax.set_visible(False)
    save_plot(fig, output_dir, "distribuicoes_numericas.png")

    if categorical_cols:
        fig, axes = plt.subplots(
            1,
            len(categorical_cols),
            figsize=(5 * len(categorical_cols), 4),
            squeeze=False,
        )
        for index, column in enumerate(categorical_cols):
            df[column].value_counts().plot(
                kind="bar", ax=axes.flat[index], edgecolor="k", alpha=0.8
            )
            axes.flat[index].set_title(f"Frequência: {column}")
            axes.flat[index].tick_params(axis="x", rotation=30)
        save_plot(fig, output_dir, "frequencias_categoricas.png")

    if len(numeric_cols) > 1:
        fig, ax = plt.subplots(figsize=(12, 7))
        corr = df[numeric_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr,
            mask=mask,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.5,
        )
        ax.set_title("Correlação — Features Numéricas")
        save_plot(fig, output_dir, "correlacao_numericas.png")

    classes = df[TARGET].unique()
    print("\n=== Teste Kruskal-Wallis — features numéricas ===")
    for column in numeric_cols:
        groups = [df.loc[df[TARGET] == class_name, column].dropna() for class_name in classes]
        non_empty_groups = [group for group in groups if not group.empty]
        if len(non_empty_groups) < 2:
            print(f"  {column}: teste não calculado (menos de 2 grupos válidos)")
            continue
        statistic, p_value = stats.kruskal(*non_empty_groups)
        significance = "Significativo" if p_value < 0.05 else "Não significativo"
        print(f"  {column}: H={statistic:.2f}, p={p_value:.4f} — {significance}")

    return numeric_cols, categorical_cols, embedding_cols


def plot_bivariate_data(df, numeric_cols, output_dir):
    top_classes = sorted(df[TARGET].unique())[:10]
    df_plot = df[df[TARGET].isin(top_classes)]
    n_cols = min(3, len(numeric_cols))
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(7 * n_cols, 4.5 * n_rows), squeeze=False
    )
    for index, column in enumerate(numeric_cols):
        sns.boxplot(
            data=df_plot,
            x=TARGET,
            y=column,
            ax=axes.flat[index],
            color="steelblue",
        )
        axes.flat[index].set_title(f"{column} (Top 10 hotéis)")
        axes.flat[index].set_xlabel("")
        axes.flat[index].tick_params(axis="x", rotation=45)
    for ax in axes.flat[len(numeric_cols) :]:
        ax.set_visible(False)
    save_plot(fig, output_dir, "analise_bivariada.png")


def build_preprocessor(numeric_cols, categorical_cols, embedding_cols):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    # O PCA é ajustado pelo Pipeline dentro de cada fold, usando somente o
    # respectivo subconjunto de treino, sem expor validação ou teste ao ajuste.
    transformers = [
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
    if embedding_cols:
        transformers.append(
            (
                "embedding_pca",
                PCA(n_components=PCA_COMPONENTS, random_state=SEED),
                embedding_cols,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def model_data(df, numeric_cols, categorical_cols, embedding_cols, output_dir):
    X = df.drop(columns=[TARGET, "hotel_id_grupo"], errors="ignore")
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    preprocessor = build_preprocessor(
        numeric_cols, categorical_cols, embedding_cols
    )
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, max_depth=6),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc_ovr",
    ]
    cv_results = {}
    summary = []
    for name, model in models.items():
        print(f"Treinando: {name}...")
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", model)]
        )
        result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=metrics,
            n_jobs=-1,
            return_train_score=False,
        )
        cv_results[name] = result
        summary.append(
            {
                "Modelo": name,
                "Acurácia": f"{result['test_accuracy'].mean():.4f} ± {result['test_accuracy'].std():.4f}",
                "Precisão": f"{result['test_precision_macro'].mean():.4f} ± {result['test_precision_macro'].std():.4f}",
                "Recall": f"{result['test_recall_macro'].mean():.4f} ± {result['test_recall_macro'].std():.4f}",
                "F1": f"{result['test_f1_macro'].mean():.4f} ± {result['test_f1_macro'].std():.4f}",
                "AUC-ROC": f"{result['test_roc_auc_ovr'].mean():.4f} ± {result['test_roc_auc_ovr'].std():.4f}",
            }
        )
        print(f"  AUC-ROC OvR={result['test_roc_auc_ovr'].mean():.4f}")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(output_dir / "resultados_validacao_cruzada.csv", index=False)
    print("\n=== Resultados — Validação Cruzada (5-fold) ===")
    print(summary_df.to_string(index=False))

    names = list(cv_results)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in [
        (axes[0], "test_roc_auc_ovr", "AUC-ROC OvR"),
        (axes[1], "test_f1_macro", "F1-macro"),
    ]:
        ax.boxplot(
            [cv_results[name][metric] for name in names],
            tick_labels=[name.replace(" ", "\n") for name in names],
            patch_artist=True,
            medianprops={"color": "red", "linewidth": 2},
        )
        ax.set_title(f"{title} por modelo (5-fold CV)")
        ax.set_ylabel(title)
        ax.tick_params(axis="x", labelsize=8)
    save_plot(fig, output_dir, "comparacao_modelos.png")

    best_name = max(
        cv_results,
        key=lambda name: cv_results[name]["test_roc_auc_ovr"].mean(),
    )
    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", models[best_name]),
        ]
    )
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)
    print(f"\nMelhor modelo (CV): {best_name}")
    if embedding_cols:
        fitted_pca = best_pipeline.named_steps["preprocessor"].named_transformers_[
            "embedding_pca"
        ]
        explained_variance = fitted_pca.explained_variance_ratio_.sum()
        print(
            f"Variância explicada pelos {PCA_COMPONENTS} componentes: "
            f"{explained_variance:.2%}"
        )
    print("\n=== Avaliação no conjunto de teste ===")
    print(classification_report(y_test, y_pred, zero_division=0))
    test_auc = roc_auc_score(
        y_test,
        y_proba,
        labels=best_pipeline.named_steps["model"].classes_,
        multi_class="ovr",
        average="macro",
    )
    print(f"AUC-ROC OvR (macro): {test_auc:.4f}")

    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, y_pred),
        display_labels=best_pipeline.named_steps["model"].classes_,
    ).plot(ax=ax, cmap="Blues", xticks_rotation="vertical")
    ax.set_title(f"Matriz de Confusão — {best_name}")
    save_plot(fig, output_dir, "matriz_confusao.png")

    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)
    with (output_dir / "preprocessor.pkl").open("wb") as file:
        pickle.dump(preprocessor, file)
    pd.DataFrame(X_train_prep).to_csv(output_dir / "X_train_prep.csv", index=False)
    pd.DataFrame(X_test_prep).to_csv(output_dir / "X_test_prep.csv", index=False)
    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_csv(output_dir / "y_test.csv", index=False)
    print(f"\nArtefatos salvos em: {output_dir}")


def main():
    warnings.filterwarnings("ignore")
    np.random.seed(SEED)
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(args.dataset)
    numeric_cols, categorical_cols, embedding_cols = explore_data(
        df, args.output_dir
    )
    plot_bivariate_data(df, numeric_cols, args.output_dir)
    model_data(
        df, numeric_cols, categorical_cols, embedding_cols, args.output_dir
    )


if __name__ == "__main__":
    main()
