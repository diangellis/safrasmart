"""
Treinamento, avaliação e comparação de modelos de ML
para previsão de produtividade de soja.

Modelos implementados:
  - LinearRegression      (baseline)
  - Ridge                 (regularização L2)
  - RandomForestRegressor (ensemble de árvores)
  - GradientBoostingRegressor (boosting – scikit-learn)
  - XGBRegressor          (XGBoost)
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

warnings.filterwarnings("ignore")

# Tenta importar XGBoost; desabilita silenciosamente se ausente
try:
    from xgboost import XGBRegressor
    _XGBOOST_OK = True
except ImportError:
    _XGBOOST_OK = False

MODELS_DIR = Path(__file__).parent.parent / "models"
DATA_DIR   = Path(__file__).parent.parent / "data"

FEATURE_COLS = [
    "safra_anterior",
    "variedade",
    "epoca",
    "chuva_mm",
    "temperatura_c",
    "deficit_hidrico",
    "geadas",
    "fertilidade",
    "calagem",
    "pragas",
]
TARGET_COL = "produtividade_sc_ha"

CAT_COLS = ["variedade", "epoca"]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]


# ---------------------------------------------------------------------------
# Pré-processador compartilhado
# ---------------------------------------------------------------------------

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Definição dos modelos
# ---------------------------------------------------------------------------

def _model_zoo() -> dict[str, Any]:
    zoo: dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=10.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=12,
            min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05,
            max_depth=5, subsample=0.8, random_state=42
        ),
    }
    if _XGBOOST_OK:
        zoo["XGBoost"] = XGBRegressor(
            n_estimators=500, learning_rate=0.05,
            max_depth=6, subsample=0.8,
            colsample_bytree=0.8, random_state=42,
            verbosity=0, eval_metric="rmse",
        )
    return zoo


def build_pipelines() -> dict[str, Pipeline]:
    return {
        name: Pipeline([("pre", build_preprocessor()), ("model", est)])
        for name, est in _model_zoo().items()
    }


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def avaliar(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1, None))) * 100)
    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4),
            "R²": round(r2, 4), "MAPE_%": round(mape, 4)}


# ---------------------------------------------------------------------------
# Treinamento principal
# ---------------------------------------------------------------------------

def treinar_todos(
    csv_path: str | Path | None = None,
    test_size: float = 0.20,
    cv_folds: int = 5,
    save: bool = True,
) -> pd.DataFrame:
    """
    Treina todos os modelos, avalia no conjunto de teste e retorna
    um DataFrame com as métricas comparativas.
    """
    if csv_path is None:
        csv_path = DATA_DIR / "safra_soja.csv"

    # Gera dataset se não existir
    if not Path(csv_path).exists():
        print("Dataset não encontrado — gerando automaticamente…")
        from data.gerar_dataset import gerar_dataset
        df = gerar_dataset(5_000)
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    pipes  = build_pipelines()
    rows   = []
    melhor = {"nome": None, "r2": -np.inf}

    for nome, pipe in pipes.items():
        print(f"  Treinando {nome}…", flush=True)
        pipe.fit(X_train, y_train)

        y_pred  = pipe.predict(X_test)
        metricas = avaliar(y_test, y_pred)

        # Cross-val R² no treino
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv_folds,
                                 scoring="r2", n_jobs=-1).mean()
        metricas["CV_R²"] = round(cv_r2, 4)
        metricas["Modelo"] = nome
        rows.append(metricas)

        if metricas["R²"] > melhor["r2"]:
            melhor = {"nome": nome, "r2": metricas["R²"], "pipe": pipe}

    resultados = pd.DataFrame(rows).set_index("Modelo")[
        ["R²", "CV_R²", "RMSE", "MAE", "MAPE_%"]
    ]

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        # Salva todos os modelos
        for nome, pipe in pipes.items():
            joblib.dump(pipe, MODELS_DIR / f"{nome}.pkl")

        # Registra o melhor modelo e métricas
        meta = {
            "melhor_modelo": melhor["nome"],
            "metricas": resultados.to_dict(),
        }
        with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"\n  ✓ Melhor modelo: {melhor['nome']} (R² = {melhor['r2']:.4f})")
        print(f"  ✓ Modelos salvos em: {MODELS_DIR.resolve()}")

    return resultados


# ---------------------------------------------------------------------------
# Carregamento e predição
# ---------------------------------------------------------------------------

def carregar_modelos() -> dict[str, Pipeline]:
    """Carrega todos os modelos .pkl do diretório models/."""
    modelos: dict[str, Pipeline] = {}
    if not MODELS_DIR.exists():
        raise FileNotFoundError(
            "Pasta 'models/' não encontrada. Execute `treinar_todos()` primeiro."
        )
    for pkl in sorted(MODELS_DIR.glob("*.pkl")):
        modelos[pkl.stem] = joblib.load(pkl)
    return modelos


def prever(entrada: dict[str, Any], modelo_nome: str = "RandomForest") -> dict[str, Any]:
    """
    Recebe um dicionário com as features e retorna a produtividade prevista
    junto com intervalo de confiança estimado (std dos estimadores base).

    Parâmetros
    ----------
    entrada : dict
        Chaves obrigatórias: ver FEATURE_COLS.
    modelo_nome : str
        Nome do arquivo .pkl (sem extensão).

    Retorna
    -------
    dict com:
        - produtividade_sc_ha  : predição pontual
        - intervalo_inferior   : estimativa pessimista (− 1σ)
        - intervalo_superior   : estimativa otimista  (+ 1σ)
        - modelo_usado         : nome do modelo
    """
    pkl_path = MODELS_DIR / f"{modelo_nome}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Modelo '{modelo_nome}' não encontrado em {MODELS_DIR}.")

    pipe = joblib.load(pkl_path)
    X    = pd.DataFrame([{col: entrada[col] for col in FEATURE_COLS}])
    pred = float(pipe.predict(X)[0])

    # Intervalo: ±1σ entre estimadores para florestas/boosting
    sigma = 0.0
    est = pipe.named_steps["model"]
    if hasattr(est, "estimators_"):
        preds_ind = np.array([e.predict(pipe.named_steps["pre"].transform(X))[0]
                              for e in est.estimators_])
        sigma = float(np.std(preds_ind))

    # Fallback: 5 % da predição
    if sigma == 0:
        sigma = pred * 0.05

    return {
        "produtividade_sc_ha": round(pred, 2),
        "intervalo_inferior":  round(max(pred - sigma, 0), 2),
        "intervalo_superior":  round(pred + sigma, 2),
        "modelo_usado":        modelo_nome,
    }


def importancias(modelo_nome: str = "RandomForest") -> pd.Series:
    """Retorna as importâncias de features do modelo escolhido."""
    pkl_path = MODELS_DIR / f"{modelo_nome}.pkl"
    pipe = joblib.load(pkl_path)
    est  = pipe.named_steps["model"]

    pre = pipe.named_steps["pre"]
    num_names = NUM_COLS
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(CAT_COLS))
    all_names = num_names + cat_names

    if hasattr(est, "feature_importances_"):
        imp = pd.Series(est.feature_importances_, index=all_names)
    elif hasattr(est, "coef_"):
        imp = pd.Series(np.abs(est.coef_), index=all_names)
    else:
        raise ValueError(f"Modelo '{modelo_nome}' não expõe importâncias.")

    return imp.sort_values(ascending=False)


# ---------------------------------------------------------------------------
# CLI rápido
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== SafraSmart — Treinamento de Modelos ===\n")
    res = treinar_todos()
    print("\nResultados comparativos:")
    print(res.to_string())
