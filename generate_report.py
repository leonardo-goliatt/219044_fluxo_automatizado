"""Gera relatório comparativo artigo-ready a partir de model_results.json.

Uso padrão na raiz do repositório:
    python generate_report.py

Também aceita caminhos customizados:
    python generate_report.py --input results/model_results.json --output-dir reports
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "results" / "model_results.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports"

METRICS = ["r2", "rmse", "mape_percent"]
OUTCOMES = ["r2", "rmse", "mape_percent", "composite_index"]
HIGHER_IS_BETTER = {"r2": True, "rmse": False, "mape_percent": False, "composite_index": True}
OUTCOME_LABELS = {
    "r2": "R²",
    "rmse": "RMSE",
    "mape_percent": "MAPE (%)",
    "composite_index": "Índice composto (0–100)",
}
SHORT_NAMES = {
    "linear_regression": "LR",
    "knn_regressor": "KNN",
    "support_vector_regression": "SVR",
    "random_forest_regressor": "RF",
}
COLORS = {
    "linear_regression": "#35618f",
    "knn_regressor": "#e28e2c",
    "support_vector_regression": "#5d9b73",
    "random_forest_regressor": "#a64b4b",
}


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Renderiza tabela GFM sem depender do pacote tabulate."""
    clean = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(clean, headers)) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend("| " + " | ".join(map(clean, row)) + " |" for row in rows)
    return "\n".join(lines)


def format_number(value: float, digits: int = 4) -> str:
    if not math.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def format_p(value: float) -> str:
    if not math.isfinite(float(value)):
        return "NA"
    if value < 0.0001:
        return "<0.0001"
    return f"{value:.4f}"


def normalize(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """Min–max normaliza valores para 0–1, orientando todos para maior=melhor."""
    values = np.asarray(values, dtype=float)
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if np.isclose(maximum, minimum):
        return np.full(values.shape, 0.5, dtype=float)
    scaled = (values - minimum) / (maximum - minimum)
    return scaled if higher_is_better else 1.0 - scaled


def collect_fold_data(report: dict[str, Any]) -> tuple[pd.DataFrame, list[str], dict[tuple[int, int], float]]:
    results = report.get("results")
    splits = report.get("splits")
    if not isinstance(results, dict) or not results:
        raise ValueError("O JSON não contém um objeto 'results' com resultados por modelo.")
    if not isinstance(splits, list) or not splits:
        raise ValueError("O JSON não contém metadados de divisão em 'splits'.")

    model_ids = list(results.keys())
    split_ratios: dict[tuple[int, int], float] = {}
    for split in splits:
        key = (int(split["seed"]), int(split["fold"]))
        train_size = int(split["train_size"])
        test_size = int(split["test_size"])
        if train_size <= 0 or test_size <= 0:
            raise ValueError(f"Tamanho de fold inválido: {key}")
        split_ratios[key] = test_size / train_size

    records: list[dict[str, Any]] = []
    expected_keys: set[tuple[int, int]] | None = None
    for model_id in model_ids:
        model = results[model_id]
        fold_rows = model.get("fold_results", [])
        keys = [(int(row["seed"]), int(row["fold"])) for row in fold_rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"O modelo {model_id} contém divisões repetidas.")
        key_set = set(keys)
        if expected_keys is None:
            expected_keys = key_set
        elif key_set != expected_keys:
            raise ValueError("Os modelos não compartilham exatamente as mesmas divisões de teste.")

        for row in fold_rows:
            key = (int(row["seed"]), int(row["fold"]))
            if key not in split_ratios:
                raise ValueError(f"Não há metadados de split para seed/fold={key}.")
            record = {
                "model_id": model_id,
                "display_name": model.get("display_name", model_id),
                "seed": key[0],
                "fold": key[1],
                "split_key": f"{key[0]}-{key[1]}",
                "test_train_ratio": split_ratios[key],
            }
            for metric in METRICS:
                if metric not in row:
                    raise ValueError(f"Métrica {metric} ausente em {model_id}, split {key}.")
                record[metric] = float(row[metric])
            records.append(record)

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise ValueError("Não há resultados de folds para analisar.")
    if frame[METRICS].isna().any().any():
        raise ValueError("Há métricas ausentes ou não numéricas nos resultados.")
    return frame, model_ids, split_ratios


def corrected_repeated_cv_test(
    values_a: pd.Series,
    values_b: pd.Series,
    test_train_ratios: pd.Series,
) -> dict[str, float]:
    """Teste t pareado corrigido para reamostragem repetida (Nadeau–Bengio).

    SE = sqrt((1/n + média(n_teste/n_treino)) * variância das diferenças).
    A correção reduz a subestimação do erro-padrão causada pela sobreposição
    entre conjuntos de treino dos folds.
    """
    differences = (values_a.astype(float) - values_b.astype(float)).to_numpy()
    n = len(differences)
    if n < 2:
        raise ValueError("São necessárias ao menos duas divisões pareadas para o teste.")
    mean_difference = float(np.mean(differences))
    variance = float(np.var(differences, ddof=1))
    ratio = float(np.mean(test_train_ratios.astype(float).to_numpy()))
    standard_error = float(np.sqrt((1.0 / n + ratio) * variance))
    degrees_freedom = n - 1

    if np.isclose(standard_error, 0.0):
        if np.isclose(mean_difference, 0.0):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = math.copysign(math.inf, mean_difference), 0.0
        ci_low = ci_high = mean_difference
    else:
        statistic = mean_difference / standard_error
        p_value = float(2.0 * student_t.sf(abs(statistic), df=degrees_freedom))
        critical = float(student_t.ppf(0.975, df=degrees_freedom))
        ci_low = mean_difference - critical * standard_error
        ci_high = mean_difference + critical * standard_error

    sd_difference = math.sqrt(variance)
    return {
        "n_paired_splits": int(n),
        "mean_difference_a_minus_b": mean_difference,
        "standard_error_corrected": standard_error,
        "ci95_low_nominal": float(ci_low),
        "ci95_high_nominal": float(ci_high),
        "t_statistic": float(statistic),
        "degrees_freedom": int(degrees_freedom),
        "p_value_raw": float(p_value),
        "paired_effect_dz": float(mean_difference / sd_difference) if sd_difference else 0.0,
        "mean_test_train_ratio": ratio,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Calcula p-valores ajustados pelo procedimento sequencial de Holm."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, original_index in enumerate(order):
        candidate = min(1.0, (m - rank) * float(p[original_index]))
        running_max = max(running_max, candidate)
        adjusted[original_index] = running_max
    return adjusted.tolist()


def compare_models(frame: pd.DataFrame, model_ids: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    indexed = frame.set_index(["model_id", "seed", "fold"])
    split_ratios = frame.drop_duplicates(["seed", "fold"]).set_index(["seed", "fold"])["test_train_ratio"]

    for outcome in OUTCOMES:
        for model_a, model_b in itertools.combinations(model_ids, 2):
            keys_a = set(
                indexed.loc[model_a].index.to_list()
            )
            keys_b = set(
                indexed.loc[model_b].index.to_list()
            )
            if keys_a != keys_b:
                raise ValueError(f"Comparação não pareada: {model_a} x {model_b}.")
            ordered_keys = sorted(keys_a)
            a = indexed.loc[model_a].reindex(ordered_keys)[outcome] if outcome in indexed.columns else None
            if outcome == "composite_index":
                a = indexed.loc[model_a].reindex(ordered_keys)["composite_index"]
                b = indexed.loc[model_b].reindex(ordered_keys)["composite_index"]
            else:
                a = indexed.loc[model_a].reindex(ordered_keys)[outcome]
                b = indexed.loc[model_b].reindex(ordered_keys)[outcome]
            ratios = pd.Series([float(split_ratios.loc[key]) for key in ordered_keys])
            test = corrected_repeated_cv_test(a, b, ratios)
            difference = test["mean_difference_a_minus_b"]
            if np.isclose(difference, 0.0):
                preferred = "Empate na estimativa pontual"
            elif HIGHER_IS_BETTER[outcome]:
                preferred = model_a if difference > 0 else model_b
            else:
                preferred = model_a if difference < 0 else model_b
            rows.append(
                {
                    "outcome": outcome,
                    "model_a": model_a,
                    "model_b": model_b,
                    "comparison": f"{SHORT_NAMES.get(model_a, model_a)} vs {SHORT_NAMES.get(model_b, model_b)}",
                    "preferred_model": preferred,
                    **test,
                }
            )

    adjusted = holm_adjust([row["p_value_raw"] for row in rows])
    for row, p_adjusted in zip(rows, adjusted):
        row["p_value_holm"] = p_adjusted
        row["significant_holm_0_05"] = bool(p_adjusted < 0.05)
    return pd.DataFrame(rows)


def prepare_composite(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    normalization: dict[str, dict[str, float]] = {}
    normalized_columns = []
    for metric in METRICS:
        values = frame[metric].to_numpy(dtype=float)
        beneficial = HIGHER_IS_BETTER[metric]
        normalized = normalize(values, higher_is_better=beneficial)
        column = f"normalized_{metric}"
        frame[column] = normalized
        normalization[metric] = {
            "minimum_observed": float(np.min(values)),
            "maximum_observed": float(np.max(values)),
            "direction": "higher_is_better" if beneficial else "lower_is_better",
            "weight": 1.0 / len(METRICS),
        }
        normalized_columns.append(column)
    frame["composite_index"] = frame[normalized_columns].mean(axis=1) * 100.0
    normalization["composite_index"] = {
        "formula": "100 * mean(normalized R2, normalized RMSE, normalized MAPE)",
        "scale": "0–100 per model-fold result; higher is better",
        "weights": {metric: 1.0 / len(METRICS) for metric in METRICS},
        "scope": "Min–max bounds computed across all evaluated models and all folds.",
    }
    return frame, normalization


def summarize_models(frame: pd.DataFrame, model_ids: list[str]) -> pd.DataFrame:
    rows = []
    for model_id in model_ids:
        subset = frame[frame["model_id"] == model_id]
        row: dict[str, Any] = {
            "model_id": model_id,
            "short_name": SHORT_NAMES.get(model_id, model_id),
            "display_name": subset["display_name"].iloc[0],
        }
        for metric in METRICS + ["composite_index"]:
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_sd"] = float(subset[metric].std(ddof=1))
        row["n_folds"] = int(len(subset))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["composite_rank"] = summary["composite_index_mean"].rank(method="min", ascending=False).astype(int)
    return summary.sort_values("composite_index_mean", ascending=False).reset_index(drop=True)


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def create_figures(frame: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> list[Path]:
    configure_plotting()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    model_ids = summary["model_id"].tolist()
    xticklabels = [SHORT_NAMES.get(model_id, model_id) for model_id in model_ids]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8), constrained_layout=True)
    panels = [
        ("r2", "R²", "R² (maior é melhor)"),
        ("rmse", "RMSE", "RMSE (menor é melhor)"),
        ("mape_percent", "MAPE", "MAPE (%) (menor é melhor)"),
    ]
    for axis, (metric, title, ylabel) in zip(axes, panels):
        means = [float(summary.loc[summary["model_id"] == model_id, f"{metric}_mean"].iloc[0]) for model_id in model_ids]
        deviations = [float(summary.loc[summary["model_id"] == model_id, f"{metric}_sd"].iloc[0]) for model_id in model_ids]
        colors = [COLORS.get(model_id, "#777777") for model_id in model_ids]
        positions = np.arange(len(model_ids))
        axis.bar(
            positions,
            means,
            yerr=deviations,
            capsize=3,
            color=colors,
            edgecolor="white",
            linewidth=0.6,
            error_kw={"elinewidth": 0.9, "capthick": 0.9},
        )
        axis.set_xticks(positions, xticklabels)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.22, linewidth=0.6)
        axis.set_axisbelow(True)
        lower = min(means[i] - deviations[i] for i in range(len(means)))
        upper = max(means[i] + deviations[i] for i in range(len(means)))
        if metric == "r2":
            axis.set_ylim(min(0.0, lower - 0.04), upper + 0.08)
        else:
            axis.set_ylim(0.0, upper + max(0.08, 0.12 * upper))
    fig.suptitle("Desempenho preditivo nos folds de teste (média ± DP)", fontsize=11, fontweight="bold")
    metric_png = figure_dir / "metrics_comparison.png"
    metric_pdf = figure_dir / "metrics_comparison.pdf"
    fig.savefig(metric_png, dpi=300, bbox_inches="tight")
    fig.savefig(metric_pdf, bbox_inches="tight")
    plt.close(fig)

    ordered = summary.sort_values("composite_index_mean", ascending=True)
    fig, axis = plt.subplots(figsize=(7.1, 3.6), constrained_layout=True)
    y_positions = np.arange(len(ordered))
    axis.barh(
        y_positions,
        ordered["composite_index_mean"].to_numpy(),
        xerr=ordered["composite_index_sd"].to_numpy(),
        capsize=3,
        color=[COLORS.get(model_id, "#777777") for model_id in ordered["model_id"]],
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 0.9, "capthick": 0.9},
    )
    axis.set_yticks(y_positions, [SHORT_NAMES.get(model_id, model_id) for model_id in ordered["model_id"]])
    axis.set_xlabel("Índice composto (0–100; maior é melhor)")
    axis.set_title("Índice composto por modelo (média ± DP entre folds)", loc="left", fontweight="bold")
    axis.grid(axis="x", alpha=0.22, linewidth=0.6)
    axis.set_axisbelow(True)
    maximum = float((ordered["composite_index_mean"] + ordered["composite_index_sd"]).max())
    axis.set_xlim(0, min(115, max(100, maximum + 7)))
    for y, value in zip(y_positions, ordered["composite_index_mean"]):
        axis.text(float(value) + 1.0, y, f"{float(value):.1f}", va="center", fontsize=8)
    index_png = figure_dir / "composite_performance.png"
    index_pdf = figure_dir / "composite_performance.pdf"
    fig.savefig(index_png, dpi=300, bbox_inches="tight")
    fig.savefig(index_pdf, bbox_inches="tight")
    plt.close(fig)

    return [metric_png, metric_pdf, index_png, index_pdf]


def format_summary_table(summary: pd.DataFrame) -> str:
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            [
                f"{row['short_name']} — {row['display_name']}",
                f"{row['r2_mean']:.4f} ± {row['r2_sd']:.4f}",
                f"{row['rmse_mean']:.4f} ± {row['rmse_sd']:.4f}",
                f"{row['mape_percent_mean']:.4f} ± {row['mape_percent_sd']:.4f}",
                f"{row['composite_index_mean']:.2f} ± {row['composite_index_sd']:.2f}",
                str(int(row["composite_rank"])),
            ]
        )
    return markdown_table(
        ["Modelo", "R² (média ± DP)", "RMSE (média ± DP)", "MAPE % (média ± DP)", "Índice composto (média ± DP)", "Posição"],
        rows,
    )


def format_model_specs(report: dict[str, Any], model_ids: list[str]) -> str:
    specs = report.get("evaluation", {}).get("model_specs", {})
    rows = []
    for model_id in model_ids:
        spec = specs.get(model_id, report.get("results", {}).get(model_id, {}))
        params = json.dumps(spec.get("parameters", {}), ensure_ascii=False, sort_keys=True)
        preprocessing = spec.get("preprocessing", "—")
        rows.append(
            [
                f"{SHORT_NAMES.get(model_id, model_id)} — {spec.get('display_name', model_id)}",
                spec.get("estimator", "—"),
                params,
                preprocessing,
            ]
        )
    return markdown_table(["Código/modelo", "Estimador", "Parâmetros", "Pré-processamento"], rows)


def format_stat_tables(tests: pd.DataFrame) -> str:
    pieces = []
    for outcome in OUTCOMES:
        subset = tests[tests["outcome"] == outcome]
        rows = []
        for _, test in subset.iterrows():
            conclusion = "Significativa" if test["significant_holm_0_05"] else "Não significativa"
            preferred = SHORT_NAMES.get(test["preferred_model"], test["preferred_model"])
            rows.append(
                [
                    test["comparison"],
                    format_number(test["mean_difference_a_minus_b"]),
                    f"[{format_number(test['ci95_low_nominal'])}; {format_number(test['ci95_high_nominal'])}]",
                    format_number(test["t_statistic"], 3),
                    format_p(test["p_value_raw"]),
                    format_p(test["p_value_holm"]),
                    preferred,
                    conclusion,
                ]
            )
        pieces.append(
            f"### {OUTCOME_LABELS[outcome]}\n\n"
            + markdown_table(
                ["Comparação", "Δ A−B", "IC 95% nominal", "t", "p bruto", "p Holm", "Melhor estimativa", "Conclusão"],
                rows,
            )
        )
    return "\n\n".join(pieces)


def build_report(
    source_path: Path,
    output_dir: Path,
    report: dict[str, Any],
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    tests: pd.DataFrame,
    normalization: dict[str, dict[str, Any]],
    figure_paths: list[Path],
) -> str:
    metadata = report.get("metadata", {})
    evaluation = report.get("evaluation", {})
    best = summary.iloc[0]
    significant = tests[tests["significant_holm_0_05"]]
    if significant.empty:
        significance_statement = (
            "Após o ajuste de Holm para as 24 comparações pareadas, nenhuma diferença atingiu "
            "o nível de 5%. Isso significa que os dados não fornecem evidência suficiente para "
            "declarar superioridade estatística entre os pares avaliados; não demonstra equivalência."
        )
    else:
        outcome_counts = significant["outcome"].value_counts().to_dict()
        counts_text = "; ".join(
            f"{OUTCOME_LABELS[outcome]}: {count}" for outcome, count in outcome_counts.items()
        )
        significance_statement = (
            f"Foram observadas {len(significant)} comparações significativas após Holm (α=0,05). "
            f"Distribuição por desfecho: {counts_text}. Consulte as tabelas para direção, intervalos e p-ajustados."
        )

    n_rows = metadata.get("n_rows", "não informado")
    n_features = metadata.get("n_features", "não informado")
    target = metadata.get("target_column", "não informado")
    seeds = evaluation.get("seeds", [])
    fold_count = int(frame["split_key"].nunique())
    data_hash = str(metadata.get("dataset_sha256", ""))
    hash_short = data_hash[:16] if data_hash else "não informado"
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    metric_figure = "figures/metrics_comparison.png"
    composite_figure = "figures/composite_performance.png"

    parts = [
        "# Relatório comparativo de desempenho preditivo",
        "",
        f"**Data de geração:** {timestamp}  ",
        f"**Entrada:** `{source_path.name}`  ",
        f"**Dados:** {n_rows} observações, {n_features} preditores; alvo `{target}`  ",
        f"**Validação:** {evaluation.get('n_splits', 5)} folds × {evaluation.get('n_repeats', len(seeds))} sementes distintas ({fold_count} divisões pareadas)",
        "",
        "## Síntese",
        "",
        (
            f"Entre as configurações avaliadas, **{best['display_name']} ({best['short_name']})** obteve "
            f"a maior média do índice composto ({best['composite_index_mean']:.2f}/100). "
            f"Esse ranking é relativo aos quatro modelos e aos folds deste experimento. "
            "As diferenças devem ser interpretadas em conjunto com as métricas individuais e os testes pareados."
        ),
        "",
        "## Dados e desenho experimental",
        "",
        (
            f"O experimento usa `{metadata.get('dataset_path', 'caminho não informado')}` com "
            f"{n_rows} linhas e {n_features} variáveis preditoras. A coluna-alvo é `{target}`. "
            f"Hash SHA-256 do CSV: `{hash_short}…`."
        ),
        "",
        (
            f"Foi aplicada validação cruzada repetida: cinco folds embaralhados para cada uma das sementes "
            f"{', '.join(map(str, seeds))}. Cada par modelo–fold é comparado no mesmo conjunto de teste. "
            "O escalonamento dos preditores está dentro do pipeline de cada modelo e é ajustado apenas "
            "com o fold de treino, evitando vazamento de informação do conjunto de teste."
        ),
        "",
        "### Configurações avaliadas",
        "",
        format_model_specs(report, list(report["results"].keys())),
        "",
        (
            "**Nota de modelagem:** o pedido mencionava SVC, mas SVC é um classificador e o alvo UCS é contínuo. "
            "Foi usado SVR (Support Vector Regression), a variante de regressão de máquinas de vetores de suporte."
        ),
        "",
        "## Métricas e índice composto",
        "",
        "R² é melhor quanto maior; RMSE e MAPE são melhores quanto menores. O RMSE está na unidade da UCS. "
        "O MAPE é apresentado em porcentagem.",
        "",
        (
            "Para reunir as três métricas, cada resultado de fold foi min–max normalizado entre todos os "
            "modelos e folds. R² foi orientado para que maior seja melhor; RMSE e MAPE foram invertidos. "
            "O índice é a média simples das três pontuações normalizadas, multiplicada por 100; cada métrica "
            "tem peso de 1/3. Os limites usados foram: "
            + "; ".join(
                f"{OUTCOME_LABELS[key]} [{normalization[key]['minimum_observed']:.4f}, {normalization[key]['maximum_observed']:.4f}]"
                for key in METRICS
            )
            + "."
        ),
        "",
        (
            "O índice composto é comparativo e dependente do conjunto de modelos avaliado: incluir ou retirar "
            "um modelo pode alterar os limites e, portanto, as pontuações. Ele não substitui a interpretação "
            "das métricas originais."
        ),
        "",
        "## Resultados",
        "",
        "Os valores na tabela são média ± desvio-padrão entre os folds de teste. Para R², RMSE e MAPE há 25 observações por modelo.",
        "",
        format_summary_table(summary),
        "",
        f"![Comparação de R², RMSE e MAPE entre modelos]({metric_figure})",
        "",
        "**Figura 1.** Desempenho nos folds de teste. As barras de erro representam ±1 desvio-padrão entre os 25 folds; para RMSE e MAPE, valores menores indicam melhor desempenho.",
        "",
        f"![Índice composto de desempenho por modelo]({composite_figure})",
        "",
        "**Figura 2.** Índice composto por modelo. As barras de erro representam ±1 desvio-padrão entre folds.",
        "",
        "## Comparações estatísticas",
        "",
        (
            "Foram realizados testes t pareados corrigidos para validação cruzada repetida, comparando os "
            "25 resultados de cada par nos mesmos folds. O erro-padrão usa a correção de reamostragem "
            "`SE = √[(1/n + média(n_teste/n_treino)) × s²_d]`, com n igual ao número de folds e s²_d "
            "a variância das diferenças pareadas. Essa correção reduz a subestimação do erro-padrão causada "
            "pela sobreposição dos conjuntos de treino."
        ),
        "",
        (
            "Os testes são bicaudais. O IC de 95% é nominal e incorpora a correção de reamostragem, mas não "
            "é simultâneo. Os p-valores foram ajustados pelo procedimento de Holm sobre as 24 comparações "
            "(seis pares × quatro desfechos, incluindo o índice composto). Considerou-se α=0,05. "
            "A diferença Δ é calculada como modelo A − modelo B; portanto, para RMSE e MAPE um Δ negativo "
            "favorece A, enquanto para R² e índice composto um Δ positivo favorece A."
        ),
        "",
        significance_statement,
        "",
        format_stat_tables(tests),
        "",
        "## Interpretação e limitações",
        "",
        (
            "O índice composto e as métricas resumem desempenho preditivo sob as divisões avaliadas, não "
            "garantem desempenho em uma população ou domínio externo. O conjunto contém 195 observações; "
            "as configurações foram avaliadas sem busca de hiperparâmetros, portanto as diferenças refletem "
            "as configurações documentadas e não necessariamente o potencial máximo de cada algoritmo."
        ),
        "",
        (
            "Embora o teste corrigido trate parcialmente a dependência entre folds, a validação cruzada "
            "repetida não cria amostras independentes. Os p-valores devem ser interpretados com cautela, "
            "especialmente para o índice composto, que é derivado das mesmas três métricas. Recomenda-se "
            "validar a conclusão em novos dados e definir previamente pesos do índice se ele for usado como "
            "critério decisório."
        ),
        "",
        "### Reprodutibilidade",
        "",
        f"- Sementes: `{seeds}`.",
        f"- Número de ajustes: {evaluation.get('model_fit_count', 'não informado')}.",
        f"- Versão do scikit-learn: `{metadata.get('scikit_learn_version', 'não informada')}`.",
        f"- Arquivo de resultados de origem: `{source_path.name}`.",
        "- Para reproduzir o relatório na raiz do repositório: `python generate_report.py`.",
        "",
    ]
    return "\n".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Arquivo JSON gerado por run_models.py.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Pasta de saída do relatório e figuras.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {input_path}")

    report = json.loads(input_path.read_text(encoding="utf-8"))
    frame, model_ids, _ = collect_fold_data(report)
    frame, normalization = prepare_composite(frame)
    summary = summarize_models(frame, model_ids)
    tests = compare_models(frame, model_ids)
    figures = create_figures(frame, summary, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown = build_report(input_path, output_dir, report, frame, summary, tests, normalization, figures)
    markdown_path = output_dir / "model_performance_report.md"
    markdown_path.write_text(markdown, encoding="utf-8")

    # CSVs de apoio mantêm as tabelas prontas para edição e análise adicional.
    summary.to_csv(output_dir / "model_summary.csv", index=False, encoding="utf-8")
    tests.to_csv(output_dir / "pairwise_statistical_tests.csv", index=False, encoding="utf-8")

    print(f"Relatório Markdown: {markdown_path}")
    print(f"Figuras: {output_dir / 'figures'}")
    print(f"Tabelas CSV: {output_dir / 'model_summary.csv'} e {output_dir / 'pairwise_statistical_tests.csv'}")
    print("\nRanking pelo índice composto:")
    for _, row in summary.iterrows():
        print(
            f"{int(row['composite_rank'])}. {row['short_name']} — {row['composite_index_mean']:.2f} "
            f"± {row['composite_index_sd']:.2f}"
        )
    significant_count = int(tests["significant_holm_0_05"].sum())
    print(f"Comparações com p-Holm < 0,05: {significant_count}/{len(tests)}")


if __name__ == "__main__":
    main()
