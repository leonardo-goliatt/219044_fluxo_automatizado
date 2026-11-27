"""Leitura e validação do conjunto de dados do projeto."""

from pathlib import Path
from typing import Optional, Union

import pandas as pd

DEFAULT_TARGET_COLUMN = "UCS (Mpa)"
DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "data.csv"


def read_data(
    data_path: Optional[Union[str, Path]] = None,
    target_column: str = DEFAULT_TARGET_COLUMN,
):
    """Carrega o CSV e retorna (X, y) como DataFrame e Series numéricos.

    Args:
        data_path: Caminho do CSV. Por padrão, usa ``data/data.csv`` ao lado
            deste módulo.
        target_column: Nome da coluna-alvo contínua.

    Raises:
        FileNotFoundError: Se o CSV não existir.
        ValueError: Se faltarem a coluna-alvo, dados numéricos ou valores válidos.
    """
    path = Path(data_path).expanduser() if data_path is not None else DEFAULT_DATA_PATH
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")

    frame = pd.read_csv(path, encoding="utf-8")
    if frame.empty:
        raise ValueError(f"O arquivo CSV está vazio: {path}")
    if target_column not in frame.columns:
        available = ", ".join(map(str, frame.columns))
        raise ValueError(
            f"Coluna-alvo {target_column!r} não encontrada. "
            f"Colunas disponíveis: {available}"
        )

    try:
        numeric = frame.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Todas as colunas usadas devem conter valores numéricos.") from exc

    if numeric.isna().any().any():
        missing = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"Há valores ausentes nas colunas: {missing}")
    if not numeric.map(lambda value: pd.notna(value) and abs(value) != float("inf")).all().all():
        raise ValueError("Há valores infinitos no conjunto de dados.")

    y = numeric[target_column].astype(float)
    X = numeric.drop(columns=[target_column]).astype(float)
    if X.shape[1] == 0:
        raise ValueError("Nenhuma variável preditora foi encontrada.")
    if len(X) < 5:
        raise ValueError("São necessárias pelo menos 5 linhas para a validação 5-fold.")

    return X, y
