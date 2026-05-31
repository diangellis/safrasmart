"""
models/treinar.py
=================
Treinamento, avaliação e predição — 5 modelos de ML.
"""
from __future__ import annotations
import json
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

try:
    from xgboost import XGBRegressor
    XGBOOST_OK = True
except ImportError:
    XGBOOST_OK = False

MODELS_DIR = Path(__file__).parent
DATA_DIR   = Path(__file__).parent.parent / "data"

FEATURE_COLS = [
    "produt_lag1", "produt_lag2", "media_movel_3a",
    "tendencia", "area_relativa",
    "temperatura_media_c", "chuva_anual_mm", "umidade_media_pct",
    "regiao",
]
TARGET_COL = "produt_sc_ha"
CAT_COLS   = ["regiao"]
NUM_COLS   = [c for c in FEATURE_COLS if c not in CAT_COLS]


def _preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ], remainder="drop")


def _zoo() -> dict[str, Any]:
    zoo = {
        "LinearRegression": LinearRegression(),
        "Ridge":            Ridge(alpha=10.0),
        "RandomForest":     RandomForestRegressor(
                                n_estimators=300, max_depth=10,
                                min_samples_leaf=3, n_jobs=-1, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(
                                n_estimators=300, learning_rate=0.05,
                                max_depth=4, subsample=0.8, random_state=42),
    }
    if XGBOOST_OK:
        zoo["XGBoost"] = XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    return zoo


def _pipelines() -> dict[str, Pipeline]:
    return {n: Pipeline([("pre", _preprocessor()), ("model", e)])
            for n, e in _zoo().items()}


def _metricas(y_true, y_pred) -> dict:
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)
    return {
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(rmse, 4),
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "MAPE": round(float(np.mean(np.abs((y_true - y_pred) /
                      np.clip(y_true, 1, None))) * 100), 4),
    }


def treinar_todos(csv_path=None, test_size=0.20, cv_folds=5, save=True) -> pd.DataFrame:
    if csv_path is None:
        csv_path = DATA_DIR / "dataset_completo.csv"

    if not Path(csv_path).exists():
        import sys; sys.path.insert(0, str(Path(__file__).parent.parent))
        from data.dados_conab import salvar_se_necessario
        salvar_se_necessario(csv_path)

    df = pd.read_csv(csv_path).dropna(subset=FEATURE_COLS + [TARGET_COL])
    X, y = df[FEATURE_COLS], df[TARGET_COL].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)

    pipes = _pipelines()
    rows  = []
    best  = {"nome": None, "r2": -np.inf}

    for nome, pipe in pipes.items():
        print(f"  Treinando {nome}…")
        pipe.fit(X_tr, y_tr)
        m = _metricas(y_te, pipe.predict(X_te))
        m["CV_R2"]  = round(float(cross_val_score(
            pipe, X_tr, y_tr, cv=cv_folds, scoring="r2", n_jobs=-1).mean()), 4)
        m["Modelo"] = nome
        rows.append(m)
        if m["R2"] > best["r2"]:
            best = {"nome": nome, "r2": m["R2"]}

    resultado = pd.DataFrame(rows).set_index("Modelo")[["R2","CV_R2","RMSE","MAE","MAPE"]]

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for nome, pipe in pipes.items():
            joblib.dump(pipe, MODELS_DIR / f"{nome}.pkl")
        meta = {
            "melhor_modelo": best["nome"],
            "xgboost_disponivel": XGBOOST_OK,
            "metricas": resultado.reset_index().to_dict(orient="records"),
        }
        (MODELS_DIR / "metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n✓ Melhor modelo: {best['nome']} (R²={best['r2']:.4f})")

    return resultado


def carregar_modelos() -> dict[str, Pipeline]:
    if not MODELS_DIR.exists():
        raise FileNotFoundError("Execute treinar_todos() primeiro.")
    return {p.stem: joblib.load(p) for p in sorted(MODELS_DIR.glob("*.pkl"))}


def modelos_disponiveis() -> list[str]:
    """Retorna lista dos modelos treinados (pkl existentes)."""
    if not MODELS_DIR.exists():
        return []
    return [p.stem for p in sorted(MODELS_DIR.glob("*.pkl"))]


def prever(entrada: dict, modelo_nome: str = "RandomForest") -> dict:
    pkl = MODELS_DIR / f"{modelo_nome}.pkl"
    if not pkl.exists():
        raise FileNotFoundError(f"Modelo '{modelo_nome}' não encontrado.")

    pipe = joblib.load(pkl)
    X    = pd.DataFrame([{c: entrada[c] for c in FEATURE_COLS}])
    pred = float(pipe.predict(X)[0])

    # Intervalo de confiança via desvio entre estimadores base
    sigma = 0.0
    est   = pipe.named_steps["model"]
    if hasattr(est, "estimators_"):
        X_pre = pipe.named_steps["pre"].transform(X)
        ests  = est.estimators_
        try:
            # RandomForest: lista plana de árvores
            preds = np.array([e.predict(X_pre)[0] for e in ests])
        except (TypeError, AttributeError):
            # GradientBoosting: lista de listas
            preds = np.array([e[0].predict(X_pre)[0] for e in ests])
        sigma = float(np.std(preds))
    if sigma == 0:
        sigma = pred * 0.04

    return {
        "produtividade_sc_ha": round(max(pred, 0), 2),
        "intervalo_inferior":  round(max(pred - sigma, 0), 2),
        "intervalo_superior":  round(pred + sigma, 2),
        "modelo_usado":        modelo_nome,
    }


def importancias(modelo_nome: str = "RandomForest") -> pd.Series:
    pkl = MODELS_DIR / f"{modelo_nome}.pkl"
    if not pkl.exists():
        raise FileNotFoundError(f"Modelo '{modelo_nome}' não encontrado.")
    pipe = joblib.load(pkl)
    est  = pipe.named_steps["model"]
    pre  = pipe.named_steps["pre"]
    nomes = NUM_COLS + list(pre.named_transformers_["cat"].get_feature_names_out(CAT_COLS))
    if hasattr(est, "feature_importances_"):
        return pd.Series(est.feature_importances_, index=nomes).sort_values(ascending=False)
    if hasattr(est, "coef_"):
        return pd.Series(np.abs(est.coef_), index=nomes).sort_values(ascending=False)
    raise ValueError(f"Modelo '{modelo_nome}' não expõe importâncias.")


if __name__ == "__main__":
    print("=== Treinamento SafraSmart ===")
    print(treinar_todos().to_string())
