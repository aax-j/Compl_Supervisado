"""Pipeline completo de EDA, modelado supervisado, validación cruzada y optimización.

Lee `data/empleados_renuncia.csv`, genera las 7 visualizaciones requeridas en
`outputs/figures/` y guarda todas las métricas exactas en `outputs/metrics/results.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"

DISPLAY_LABELS: dict[str, str] = {
    "edad": "Edad",
    "años_en_empresa": "Años en empresa",
    "salario_mensual": "Salario mensual (USD)",
    "horas_extra_semana": "Horas extra / semana",
    "satisfaccion_laboral": "Satisfacción laboral",
    "num_proyectos_año": "Proyectos / año",
    "distancia_casa_trabajo_km": "Distancia (km)",
    "ultima_evaluacion_desempeño": "Evaluación desempeño",
    "capacitaciones_recibidas": "Capacitaciones / año",
    "tiene_ascenso_ultimos_2_años": "Ascenso últimos 2 años",
    "renuncia": "Renuncia",
}


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Calcula métricas binarias completas y cuadrantes de matriz de confusión."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "auc_roc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def run_eda(df: pd.DataFrame, figures_dir: Path) -> dict[str, Any]:
    """Ejecuta el Análisis Exploratorio (puntos 1-4) y guarda los gráficos."""
    # 1. Estadísticas descriptivas completas
    desc = df.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    descriptive_stats = {
        col: {stat: round(float(val), 4) for stat, val in row.items()}
        for col, row in desc.iterrows()
    }

    # 2. Heatmap de correlación e identificación del Top 3 con `renuncia`
    corr_matrix = df.corr(numeric_only=True)
    corr_renamed = corr_matrix.rename(index=DISPLAY_LABELS, columns=DISPLAY_LABELS)

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    sns.heatmap(
        corr_renamed,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.6,
        square=True,
        cbar_kws={"shrink": 0.8, "label": "Correlación de Pearson"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title(
        "Matriz de Correlación de Pearson entre Variables del Dataset",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_01_correlacion_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    corr_target = corr_matrix["renuncia"].drop("renuncia")
    top3_idx = corr_target.abs().sort_values(ascending=False).head(3).index
    top3_correlations = [
        {
            "variable": col,
            "etiqueta": DISPLAY_LABELS[col],
            "correlacion": round(float(corr_target[col]), 4),
            "abs_correlacion": round(float(abs(corr_target[col])), 4),
        }
        for col in top3_idx
    ]

    # 3. Distribución de la variable objetivo `renuncia`
    counts = df["renuncia"].value_counts().sort_index()
    total = int(len(df))
    n_stay = int(counts.get(0, 0))
    n_leave = int(counts.get(1, 0))
    pct_stay = round(100.0 * n_stay / total, 2)
    pct_leave = round(100.0 * n_leave / total, 2)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.bar(
        ["Se quedó (0)", "Renunció (1)"],
        [n_stay, n_leave],
        color=["#2563EB", "#DC2626"],
        width=0.52,
        edgecolor="#1E293B",
        linewidth=0.8,
    )
    for bar, count, pct in zip(bars, [n_stay, n_leave], [pct_stay, pct_leave]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.015,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_ylim(0, max(n_stay, n_leave) * 1.18)
    ax.set_ylabel("Número de empleados", fontsize=10.5)
    ax.set_title(
        f"Distribución de la Variable Objetivo: renuncia (N = {total})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_02_distribucion_renuncia.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Boxplots de `salario_mensual` y `satisfaccion_laboral` por `renuncia`
    df_plot = df.copy()
    df_plot["estado_renuncia"] = df_plot["renuncia"].map(
        {0: "Se quedó (0)", 1: "Renunció (1)"}
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    palette = {"Se quedó (0)": "#3B82F6", "Renunció (1)": "#EF4444"}
    order = ["Se quedó (0)", "Renunció (1)"]

    sns.boxplot(
        data=df_plot,
        x="estado_renuncia",
        y="salario_mensual",
        hue="estado_renuncia",
        order=order,
        palette=palette,
        legend=False,
        width=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Salario Mensual según Renuncia", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Salario mensual (USD)", fontsize=10.5)

    sns.boxplot(
        data=df_plot,
        x="estado_renuncia",
        y="satisfaccion_laboral",
        hue="estado_renuncia",
        order=order,
        palette=palette,
        legend=False,
        width=0.5,
        ax=axes[1],
    )
    axes[1].set_title("Satisfacción Laboral según Renuncia", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Satisfacción laboral (1 a 5)", fontsize=10.5)
    axes[1].set_yticks([1, 2, 3, 4, 5])

    # Anotar medianas sobre cada caja
    group_stats: dict[str, Any] = {}
    for ax, col, unit in [
        (axes[0], "salario_mensual", "$"),
        (axes[1], "satisfaccion_laboral", ""),
    ]:
        col_summary = {}
        for idx, (label, cls_val) in enumerate([("Se quedó (0)", 0), ("Renunció (1)", 1)]):
            subset = df.loc[df["renuncia"] == cls_val, col]
            med = float(subset.median())
            mean = float(subset.mean())
            q1 = float(subset.quantile(0.25))
            q3 = float(subset.quantile(0.75))
            col_summary[str(cls_val)] = {
                "mean": round(mean, 2),
                "median": round(med, 2),
                "q1": round(q1, 2),
                "q3": round(q3, 2),
            }
            txt = f"Med: {unit}{med:,.0f}" if unit == "$" else f"Med: {med:.1f} | Media: {mean:.2f}"
            offset = (subset.max() - subset.min()) * 0.04
            ax.text(
                idx,
                med + offset,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85, "edgecolor": "#CBD5E1"},
            )
        group_stats[col] = col_summary

    fig.suptitle(
        "Comparación de Salario y Satisfacción Laboral por Estado de Renuncia",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(
        figures_dir / "fig_03_boxplots_salario_satisfaccion.png",
        bbox_inches="tight",
    )
    plt.close(fig)

    return {
        "n_rows": total,
        "n_features": int(df.shape[1] - 1),
        "class_distribution": {
            "0_count": n_stay,
            "1_count": n_leave,
            "0_pct": pct_stay,
            "1_pct": pct_leave,
            "imbalance_ratio": round(n_stay / max(n_leave, 1), 2),
        },
        "descriptive_stats": descriptive_stats,
        "top3_correlations": top3_correlations,
        "all_correlations_with_target": {
            k: round(float(v), 4) for k, v in corr_target.items()
        },
        "boxplot_stats": group_stats,
    }


def _build_base_models(pos_weight: float) -> dict[str, Any]:
    """Instancia los 3 modelos supervisados base con semilla fija."""
    return {
        "Regresión Logística": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting (XGBoost)": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
    }


def _get_param_grid(model_name: str, pos_weight: float) -> dict[str, list[Any]]:
    """Define la grilla de al menos 4 hiperparámetros para el modelo ganador."""
    if model_name == "Gradient Boosting (XGBoost)":
        return {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [2, 3, 5],
            "model__learning_rate": [0.03, 0.08, 0.15],
            "model__subsample": [0.75, 0.9, 1.0],
        }
    if model_name == "Random Forest":
        return {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [4, 7, 12, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        }
    return {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__penalty": ["l1", "l2"],
        "model__solver": ["liblinear"],
        "model__class_weight": ["balanced", {0: 1, 1: 2}, {0: 1, 1: 3}],
    }


def run_modeling_and_optimization(
    df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Any]:
    """Ejecuta el modelado (puntos 5-11) y optimización CV/GridSearch (12-14)."""
    feature_cols = [c for c in df.columns if c != "renuncia"]
    X = df[feature_cols]
    y = df["renuncia"].to_numpy()

    # 5. Split 80% entrenamiento / 20% prueba estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 6. Estandarización ajustada EXCLUSIVAMENTE sobre el conjunto de entrenamiento
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    models = _build_base_models(pos_weight)

    # 7-8. Entrenamiento, predicción y cálculo de métricas en test
    base_metrics: dict[str, Any] = {}
    roc_curves_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    conf_matrices: dict[str, np.ndarray] = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        metrics = _evaluate_predictions(y_test, y_pred, y_prob)
        base_metrics[name] = metrics

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves_data[name] = (fpr, tpr, metrics["auc_roc"])
        conf_matrices[name] = confusion_matrix(y_test, y_pred)

    # 9. Curva ROC comparativa de los 3 modelos en una sola figura
    colors = {
        "Regresión Logística": "#2563EB",
        "Random Forest": "#059669",
        "Gradient Boosting (XGBoost)": "#DC2626",
    }
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for name, (fpr, tpr, auc_val) in roc_curves_data.items():
        ax.plot(
            fpr,
            tpr,
            lw=2.3,
            color=colors[name],
            label=f"{name} (AUC = {auc_val:.4f})",
        )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        lw=1.4,
        color="#64748B",
        label="Clasificador Aleatorio (AUC = 0.5000)",
    )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)", fontsize=10.5)
    ax.set_ylabel("Tasa de Verdaderos Positivos (Recall)", fontsize=10.5)
    ax.set_title(
        "Comparación de Curvas ROC — Modelos Supervisados (Test 20%)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_04_curvas_roc_comparativa.png", bbox_inches="tight")
    plt.close(fig)

    # 10. Matrices de confusión de los 3 modelos
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    class_names = ["Se quedó (0)", "Renunció (1)"]
    for ax, (name, cm) in zip(axes, conf_matrices.items()):
        row_sums = cm.sum(axis=1, keepdims=True)
        pcts = cm / np.maximum(row_sums, 1) * 100.0
        annot = np.array(
            [
                [f"{cm[i, j]}\n({pcts[i, j]:.1f}%)" for j in range(2)]
                for i in range(2)
            ]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=1.0,
            linecolor="white",
            annot_kws={"size": 10.5, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(name, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Predicción", fontsize=9.5)
        ax.set_ylabel("Valor Real" if ax is axes[0] else "", fontsize=9.5)

    fig.suptitle(
        "Matrices de Confusión sobre el Conjunto de Prueba (n = 120)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_05_matrices_confusion.png", bbox_inches="tight")
    plt.close(fig)

    # 11. Feature importance para Random Forest y Gradient Boosting (XGBoost)
    rf_model = models["Random Forest"]
    xgb_model = models["Gradient Boosting (XGBoost)"]

    rf_imp = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=True)
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for ax, imp_series, title, color in [
        (axes[0], rf_imp, "Random Forest — Importancia (Gini)", "#059669"),
        (axes[1], xgb_imp, "XGBoost — Importancia (Gain)", "#DC2626"),
    ]:
        labels = [DISPLAY_LABELS[c] for c in imp_series.index]
        bars = ax.barh(labels, imp_series.values, color=color, alpha=0.88, edgecolor="#1E293B")
        for bar, val in zip(bars, imp_series.values):
            ax.text(
                val + imp_series.max() * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=8.5,
                color="#0F172A",
            )
        ax.set_xlim(0, imp_series.max() * 1.18)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Importancia relativa", fontsize=10)
        ax.grid(axis="y", visible=False)

    fig.suptitle(
        "Importancia de Variables en Modelos Basados en Árboles",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_06_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    feature_importance_data = {
        "random_forest": [
            {
                "variable": k,
                "etiqueta": DISPLAY_LABELS[k],
                "importancia": round(float(v), 4),
            }
            for k, v in rf_imp.sort_values(ascending=False).items()
        ],
        "xgboost": [
            {
                "variable": k,
                "etiqueta": DISPLAY_LABELS[k],
                "importancia": round(float(v), 4),
            }
            for k, v in xgb_imp.sort_values(ascending=False).items()
        ],
    }

    # Selección del mejor modelo base por F1-Score (desempate por AUC-ROC)
    best_model_name = max(
        base_metrics.keys(),
        key=lambda m: (base_metrics[m]["f1_score"], base_metrics[m]["auc_roc"]),
    )
    best_base_estimator = clone(models[best_model_name])

    # 12. Validación Cruzada Estratificada (k=5) usando Pipeline sin fuga de datos
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    base_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", clone(best_base_estimator)),
        ]
    )
    cv_scores_base = cross_val_score(
        base_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )

    # 13. GridSearchCV sobre Pipeline en (X_train, y_train)
    param_grid = _get_param_grid(best_model_name, pos_weight)
    grid_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", clone(best_base_estimator)),
        ]
    )
    grid_search = GridSearchCV(
        estimator=grid_pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        refit=True,
        n_jobs=-1,
        return_train_score=False,
    )
    grid_search.fit(X_train, y_train)

    best_opt_pipeline = grid_search.best_estimator_
    cv_scores_opt = cross_val_score(
        best_opt_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )

    # Evaluar modelo optimizado en X_test SIN escalar manualmente (el Pipeline escala adentro)
    y_pred_opt = best_opt_pipeline.predict(X_test)
    y_prob_opt = best_opt_pipeline.predict_proba(X_test)[:, 1]
    opt_test_metrics = _evaluate_predictions(y_test, y_pred_opt, y_prob_opt)

    # Análisis cuantitativo de impacto marginal por hiperparámetro en cv_results_
    cv_df = pd.DataFrame(grid_search.cv_results_)
    param_impact: dict[str, Any] = {}
    for param_key in param_grid.keys():
        col_name = f"param_{param_key}"
        grouped = (
            cv_df.groupby(cv_df[col_name].astype(str))["mean_test_score"]
            .mean()
            .sort_values(ascending=False)
        )
        clean_name = param_key.replace("model__", "")
        param_impact[clean_name] = {
            "scores_by_value": {str(k): round(float(v), 4) for k, v in grouped.items()},
            "range_impact": round(float(grouped.max() - grouped.min()), 4),
        }

    most_impactful_param = max(
        param_impact.keys(),
        key=lambda p: param_impact[p]["range_impact"],
    )

    # 14. Gráfico comparativo Base vs Optimizado + Impacto de Hiperparámetros
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
    metric_labels = ["Accuracy", "Precisión", "Recall", "F1-Score", "AUC-ROC"]
    base_vals = [base_metrics[best_model_name][k] for k in metric_keys]
    opt_vals = [opt_test_metrics[k] for k in metric_keys]

    x_pos = np.arange(len(metric_labels))
    width = 0.36
    b1 = axes[0].bar(x_pos - width / 2, base_vals, width, label="Modelo Base", color="#64748B")
    b2 = axes[0].bar(x_pos + width / 2, opt_vals, width, label="GridSearchCV Optimizado", color="#2563EB")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[0].set_ylim(0, 1.08)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(metric_labels, fontsize=9.5)
    axes[0].set_ylabel("Puntuación en Test", fontsize=10)
    axes[0].set_title(f"{best_model_name}: Base vs Optimizado", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(axis="x", visible=False)

    imp_series = pd.Series(
        {k: v["range_impact"] for k, v in param_impact.items()}
    ).sort_values(ascending=True)
    bars_imp = axes[1].barh(imp_series.index, imp_series.values, color="#0D9488", edgecolor="#1E293B")
    for bar, val in zip(bars_imp, imp_series.values):
        axes[1].text(
            val + max(imp_series.max(), 0.001) * 0.03,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=9,
        )
    axes[1].set_xlim(0, max(imp_series.max(), 0.01) * 1.24)
    axes[1].set_xlabel("Rango de variación en F1-Score CV (máx - mín)", fontsize=9.5)
    axes[1].set_title("Impacto Marginal de Hiperparámetros (GridSearchCV)", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="y", visible=False)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_07_optimizacion_comparativa.png", bbox_inches="tight")
    plt.close(fig)

    clean_best_params = {
        k.replace("model__", ""): v for k, v in grid_search.best_params_.items()
    }
    clean_grid = {
        k.replace("model__", ""): v for k, v in param_grid.items()
    }

    return {
        "split": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_pos": int((y_train == 1).sum()),
            "test_pos": int((y_test == 1).sum()),
            "scale_pos_weight_train": round(pos_weight, 4),
            "random_state": RANDOM_STATE,
        },
        "base_models": base_metrics,
        "feature_importance": feature_importance_data,
        "best_base_model_name": best_model_name,
        "cross_validation_base": {
            "k": 5,
            "folds_f1": [round(float(s), 4) for s in cv_scores_base],
            "f1_mean": round(float(cv_scores_base.mean()), 4),
            "f1_std": round(float(cv_scores_base.std()), 4),
        },
        "grid_search": {
            "n_candidates": int(len(cv_df)),
            "param_grid": clean_grid,
            "best_params": clean_best_params,
            "best_cv_f1_mean": round(float(grid_search.best_score_), 4),
            "cv_opt_folds_f1": [round(float(s), 4) for s in cv_scores_opt],
            "cv_opt_f1_mean": round(float(cv_scores_opt.mean()), 4),
            "cv_opt_f1_std": round(float(cv_scores_opt.std()), 4),
            "optimized_test_metrics": opt_test_metrics,
            "param_impact": param_impact,
            "most_impactful_param": most_impactful_param,
        },
    }


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    data_path = root_dir / "data" / "empleados_renuncia.csv"
    figures_dir = root_dir / "outputs" / "figures"
    metrics_dir = root_dir / "outputs" / "metrics"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, encoding="utf-8")
    eda_results = run_eda(df, figures_dir)
    modeling_results = run_modeling_and_optimization(df, figures_dir)

    results = {
        "eda": eda_results,
        "modeling": modeling_results,
    }
    out_json = metrics_dir / "results.json"
    out_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Resultados guardados en: {out_json}")
    print(f"Mejor modelo base: {modeling_results['best_base_model_name']}")
    print("Métricas base (Test):")
    for model_name, metrics in modeling_results["base_models"].items():
        print(
            f"  - {model_name}: Acc={metrics['accuracy']:.4f}, "
            f"Prec={metrics['precision']:.4f}, Rec={metrics['recall']:.4f}, "
            f"F1={metrics['f1_score']:.4f}, AUC={metrics['auc_roc']:.4f}"
        )
    gs = modeling_results["grid_search"]
    opt_m = gs["optimized_test_metrics"]
    print(
        f"CV Base (5-fold F1): {modeling_results['cross_validation_base']['f1_mean']:.4f} "
        f"+/- {modeling_results['cross_validation_base']['f1_std']:.4f}"
    )
    print(f"GridSearchCV mejores params: {gs['best_params']}")
    print(
        f"Optimizado (Test): Acc={opt_m['accuracy']:.4f}, Prec={opt_m['precision']:.4f}, "
        f"Rec={opt_m['recall']:.4f}, F1={opt_m['f1_score']:.4f}, AUC={opt_m['auc_roc']:.4f}"
    )


if __name__ == "__main__":
    main()
