"""Compara quatro modelos de regressão com validação cruzada repetida 5-fold.

Execução padrão, a partir de qualquer diretório:
    python run_models.py

O arquivo JSON detalha configuração, versões, divisões, métricas por fold,
previsões out-of-fold e resumos agregados.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from read_data import DEFAULT_TARGET_COLUMN, read_data

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ROOT / "data" / "data.csv"
DEFAULT_OUTPUT_PATH = ROOT / "results" / "model_results.json"
DEFAULT_SEEDS = [42, 123, 2024, 2025, 31415]
N_SPLITS = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula R², RMSE e MAPE em percentual."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.size == 0 or actual.size != predicted.size:
        raise ValueError("y_true e y_pred precisam ter o mesmo tamanho não vazio.")
    if np.any(actual == 0):
        raise ValueError("MAPE não está definido quando o valor observado é zero.")

    return {
        "r2": float(r2_score(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape_percent": float(np.mean(np.abs((actual - predicted) / np.abs(actual))) * 100.0),
    }


def summarize_values(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def create_estimators(forest_seed: int) -> dict[str, Any]:
    """Constrói estimadores novos; escalonamento é ajustado dentro de cada fold."""
    return {
        "linear_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("estimator", LinearRegression()),
            ]
        ),
        "knn_regressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("estimator", KNeighborsRegressor(n_neighbors=5, weights="uniform", p=2)),
            ]
        ),
        # SVC é classificador. Como UCS é uma variável contínua, SVR é o
        # equivalente de regressão apropriado para avaliar esta tarefa.
        "support_vector_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("estimator", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")),
            ]
        ),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=300,
            criterion="squared_error",
            max_features=1.0,
            random_state=forest_seed,
            n_jobs=-1,
        ),
    }


def model_descriptions() -> dict[str, dict[str, Any]]:
    return {
        "linear_regression": {
            "display_name": "Regressão linear",
            "estimator": "sklearn.linear_model.LinearRegression",
            "parameters": {"fit_intercept": True},
            "preprocessing": "StandardScaler ajustado somente nos dados de treino de cada fold.",
        },
        "knn_regressor": {
            "display_name": "KNN regressor",
            "estimator": "sklearn.neighbors.KNeighborsRegressor",
            "parameters": {"n_neighbors": 5, "weights": "uniform", "p": 2},
            "preprocessing": "StandardScaler ajustado somente nos dados de treino de cada fold.",
        },
        "support_vector_regression": {
            "display_name": "SVR (substitui SVC para regressão)",
            "estimator": "sklearn.svm.SVR",
            "requested_model": "SVC",
            "reason_for_substitution": (
                "SVC é classificador e não aceita UCS contínuo como alvo; foi usado SVR, "
                "a versão de Support Vector Machine para regressão."
            ),
            "parameters": {"kernel": "rbf", "C": 1.0, "epsilon": 0.1, "gamma": "scale"},
            "preprocessing": "StandardScaler ajustado somente nos dados de treino de cada fold.",
        },
        "random_forest_regressor": {
            "display_name": "Random forest regressor",
            "estimator": "sklearn.ensemble.RandomForestRegressor",
            "parameters": {
                "n_estimators": 300,
                "criterion": "squared_error",
                "max_features": 1.0,
                "n_jobs": -1,
                "random_state": "seed + índice do fold",
            },
            "preprocessing": "Nenhum escalonamento; modelo baseado em árvores.",
        },
    }


def relative_or_absolute(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def run_experiment(
    data_path: Path,
    output_path: Path,
    target_column: str,
    seeds: list[int],
) -> dict[str, Any]:
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Informe exatamente cinco sementes aleatórias distintas.")
    if any(seed < 0 or seed > 2**32 - 1 for seed in seeds):
        raise ValueError("Cada semente deve estar entre 0 e 2**32 - 1.")

    data_path = data_path.expanduser().resolve()
    X, y = read_data(data_path=data_path, target_column=target_column)
    if np.any(y.to_numpy(dtype=float) == 0):
        raise ValueError("MAPE não pode ser calculado: a coluna-alvo contém zero.")

    row_count = len(X)
    descriptions = model_descriptions()
    model_results: dict[str, dict[str, Any]] = {}
    predictions_by_seed: dict[str, dict[int, np.ndarray]] = {}
    for model_id, description in descriptions.items():
        model_results[model_id] = {
            **description,
            "fold_results": [],
            "per_seed_metrics": [],
            "summary": {},
        }
        predictions_by_seed[model_id] = {
            str(seed): np.full(row_count, np.nan, dtype=float) for seed in seeds
        }

    split_details: list[dict[str, Any]] = []
    y_array = y.to_numpy(dtype=float)

    for seed in seeds:
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold_number, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
            forest_seed = int((seed + fold_number) % (2**32 - 1))
            split_details.append(
                {
                    "seed": int(seed),
                    "fold": int(fold_number),
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "train_indices_zero_based": train_idx.astype(int).tolist(),
                    "test_indices_zero_based": test_idx.astype(int).tolist(),
                    "random_forest_random_state": forest_seed,
                }
            )

            estimators = create_estimators(forest_seed)
            for model_id, estimator in estimators.items():
                X_train = X.iloc[train_idx]
                X_test = X.iloc[test_idx]
                y_train = y.iloc[train_idx]
                y_test = y_array[test_idx]

                estimator.fit(X_train, y_train)
                y_pred = np.asarray(estimator.predict(X_test), dtype=float).reshape(-1)
                fold_metrics = compute_metrics(y_test, y_pred)
                predictions_by_seed[model_id][str(seed)][test_idx] = y_pred

                prediction_rows = []
                for row_index, actual, predicted in zip(test_idx, y_test, y_pred):
                    prediction_rows.append(
                        {
                            "row_index_zero_based": int(row_index),
                            "actual": float(actual),
                            "predicted": float(predicted),
                            "absolute_error": float(abs(actual - predicted)),
                            "absolute_percentage_error_percent": float(
                                abs((actual - predicted) / abs(actual)) * 100.0
                            ),
                        }
                    )

                model_results[model_id]["fold_results"].append(
                    {
                        "seed": int(seed),
                        "fold": int(fold_number),
                        "train_size": int(len(train_idx)),
                        "test_size": int(len(test_idx)),
                        "random_forest_random_state": (
                            forest_seed if model_id == "random_forest_regressor" else None
                        ),
                        **fold_metrics,
                        "test_predictions": prediction_rows,
                    }
                )

    metric_names = ["r2", "rmse", "mape_percent"]
    for model_id, model_result in model_results.items():
        per_seed_metrics = []
        seed_predictions = []
        for seed in seeds:
            pred = predictions_by_seed[model_id][str(seed)]
            if np.isnan(pred).any():
                missing_rows = np.flatnonzero(np.isnan(pred)).astype(int).tolist()
                raise RuntimeError(f"Predições OOF ausentes para {model_id}, seed={seed}: {missing_rows}")
            metrics = compute_metrics(y_array, pred)
            per_seed_metrics.append({"seed": int(seed), **metrics})
            seed_predictions.append(pred)

        all_fold_metrics = {
            metric: summarize_values([float(fold[metric]) for fold in model_result["fold_results"]])
            for metric in metric_names
        }
        per_seed_summary = {
            metric: summarize_values([float(result[metric]) for result in per_seed_metrics])
            for metric in metric_names
        }
        stacked_predictions = np.vstack(seed_predictions)
        pooled_actual = np.tile(y_array, len(seeds))
        pooled_predicted = stacked_predictions.reshape(-1)
        mean_prediction_by_row = np.mean(stacked_predictions, axis=0)
        std_prediction_by_row = np.std(stacked_predictions, axis=0, ddof=1)

        model_result["per_seed_metrics"] = per_seed_metrics
        model_result["summary"] = {
            "fold_metric_distribution_across_all_repeats": all_fold_metrics,
            "per_seed_oof_metric_distribution": per_seed_summary,
            "pooled_oof_metrics_all_repeats": compute_metrics(pooled_actual, pooled_predicted),
            "metrics_using_mean_oof_prediction_per_row": compute_metrics(y_array, mean_prediction_by_row),
            "total_oof_predictions": int(stacked_predictions.size),
            "unique_rows": int(row_count),
            "predictions_per_row": int(len(seeds)),
            "mean_prediction_by_row": [
                {
                    "row_index_zero_based": int(index),
                    "actual": float(y_array[index]),
                    "mean_predicted_across_seeds": float(mean_prediction_by_row[index]),
                    "std_predicted_across_seeds": float(std_prediction_by_row[index]),
                }
                for index in range(row_count)
            ],
        }

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "run_models.py",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "dataset_path": relative_or_absolute(data_path),
        "dataset_sha256": sha256_file(data_path),
        "n_rows": int(row_count),
        "n_features": int(X.shape[1]),
        "columns": list(X.columns) + [target_column],
        "feature_columns": list(X.columns),
        "target_column": target_column,
        "target_min": float(y.min()),
        "target_max": float(y.max()),
    }
    evaluation = {
        "problem_type": "supervised regression",
        "strategy": "Repeated 5-fold cross-validation, once per distinct random seed",
        "n_splits": N_SPLITS,
        "n_repeats": len(seeds),
        "seeds": [int(seed) for seed in seeds],
        "shuffle": True,
        "split_count": int(N_SPLITS * len(seeds)),
        "model_fit_count": int(N_SPLITS * len(seeds) * len(descriptions)),
        "index_convention": "Zero-based row indices excluding the CSV header",
        "metric_definitions": {
            "r2": "Coefficient of determination on each test fold; can be negative.",
            "rmse": "Square root of mean squared error, in the target units.",
            "mape_percent": "Mean absolute percentage error multiplied by 100; reported as percent.",
        },
        "preprocessing_note": (
            "StandardScaler is inside each sklearn Pipeline, so it is fitted only on each training fold."
        ),
        "svc_note": (
            "SVC is a classifier and is not suitable for continuous UCS. SVR was used as the support-vector regression model."
        ),
        "model_specs": descriptions,
    }

    report = {
        "metadata": metadata,
        "evaluation": evaluation,
        "splits": split_details,
        "results": model_results,
    }

    output_path = output_path.expanduser()
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file_handle:
        json.dump(report, file_handle, ensure_ascii=False, indent=2, allow_nan=False)
        file_handle.write("\n")

    print(f"Dados: {metadata['n_rows']} linhas; {metadata['n_features']} preditores; alvo={target_column}")
    print(f"Avaliação: {N_SPLITS} folds x {len(seeds)} sementes = {N_SPLITS * len(seeds)} divisões")
    print("\nMétricas médias por fold (25 folds por modelo):")
    print(f"{'Modelo':40s} {'R² média ± DP':22s} {'RMSE média ± DP':24s} {'MAPE % média ± DP':24s}")
    for model_id, model_result in model_results.items():
        summary = model_result["summary"]["fold_metric_distribution_across_all_repeats"]
        display = model_result["display_name"]
        print(
            f"{display:40s} "
            f"{summary['r2']['mean']:.4f} ± {summary['r2']['std']:.4f}  "
            f"{summary['rmse']['mean']:.4f} ± {summary['rmse']['std']:.4f}  "
            f"{summary['mape_percent']['mean']:.4f} ± {summary['mape_percent']['std']:.4f}"
        )
    print(f"\nJSON completo: {output_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Caminho do CSV de entrada.")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Caminho do JSON de resultados."
    )
    parser.add_argument("--target", default=DEFAULT_TARGET_COLUMN, help="Coluna-alvo contínua.")
    parser.add_argument(
        "--seeds",
        nargs=5,
        type=int,
        default=DEFAULT_SEEDS,
        metavar=("S1", "S2", "S3", "S4", "S5"),
        help="Exatamente cinco sementes distintas (padrão: %(default)s).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_experiment(
        data_path=args.data,
        output_path=args.output,
        target_column=args.target,
        seeds=list(args.seeds),
    )


if __name__ == "__main__":
    main()
