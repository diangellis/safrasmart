"""
Geração de dataset sintético de produtividade de soja.

Os dados são gerados com base em relações agronômicas conhecidas
para o cultivo de soja no Brasil (Cerrado e Sul).

Referências:
  - Embrapa Soja — Tecnologias de Produção de Soja
  - CONAB — Séries históricas de produtividade
  - Boletins do MAPA / ZARC (Zoneamento Agrícola de Risco Climático)
"""

import numpy as np
import pandas as pd

SEED = 42


def _chuva_fator(chuva_mm: np.ndarray) -> np.ndarray:
    """Fator de ajuste pela precipitação acumulada no ciclo."""
    ideal = 800.0
    return np.clip(1.0 - np.abs(chuva_mm - ideal) / ideal * 0.35, 0.60, 1.15)


def _temp_fator(temp_c: np.ndarray) -> np.ndarray:
    """Fator de penalização por temperatura fora da faixa ótima (22–30 °C)."""
    fator = np.ones_like(temp_c, dtype=float)
    quente = temp_c > 30
    frio = temp_c < 22
    fator[quente] -= (temp_c[quente] - 30) * 0.025
    fator[frio]   -= (22 - temp_c[frio])  * 0.020
    return np.clip(fator, 0.60, 1.10)


def gerar_dataset(n: int = 5_000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- Variáveis independentes ------------------------------------------------
    area            = rng.uniform(50, 2_000, n)
    safra_anterior  = rng.normal(55, 10, n).clip(20, 90)
    variedade       = rng.choice(["convencional", "rr", "intacta", "vmax"], n,
                                  p=[0.15, 0.40, 0.30, 0.15])
    epoca           = rng.choice(["cedo", "ideal", "tardio"], n, p=[0.20, 0.60, 0.20])
    chuva           = rng.normal(780, 180, n).clip(200, 1_400)
    temperatura     = rng.normal(26, 3, n).clip(18, 36)
    deficit_hidrico = rng.beta(2, 8, n) * 60        # 0–60 %
    geadas          = rng.choice([0, 1, 2, 3], n, p=[0.70, 0.18, 0.08, 0.04])
    fertilidade     = rng.choice([1, 2, 3, 4, 5], n, p=[0.10, 0.20, 0.35, 0.25, 0.10])
    calagem         = rng.choice([0, 1, 2], n, p=[0.15, 0.40, 0.45])
    pragas          = rng.choice([1, 2, 3], n, p=[0.20, 0.55, 0.25])
    preco_saca      = rng.normal(145, 25, n).clip(70, 280)
    custo_ha        = rng.normal(4_200, 600, n).clip(1_500, 9_000)

    # --- Multiplicadores por categoria -----------------------------------------
    var_mult   = {"convencional": 0.92, "rr": 1.00, "intacta": 1.06, "vmax": 1.08}
    epoc_mult  = {"cedo": 0.95, "ideal": 1.00, "tardio": 0.93}
    fert_mult  = {1: 0.82, 2: 0.91, 3: 1.00, 4: 1.07, 5: 1.14}
    calag_mult = {0: 0.92, 1: 0.97, 2: 1.00}
    prag_mult  = {1: 0.88, 2: 1.00, 3: 1.06}

    # --- Produtividade base (sc/ha) --------------------------------------------
    prod = safra_anterior.copy()
    prod *= np.vectorize(var_mult.get)(variedade)
    prod *= np.vectorize(epoc_mult.get)(epoca)
    prod *= _chuva_fator(chuva)
    prod *= _temp_fator(temperatura)
    prod *= 1 - deficit_hidrico / 100 * 0.50
    prod *= 1 - geadas * 0.07
    prod *= np.vectorize(fert_mult.get)(fertilidade)
    prod *= np.vectorize(calag_mult.get)(calagem)
    prod *= np.vectorize(prag_mult.get)(pragas)

    # Ruído residual realista (~5 % CV)
    prod += rng.normal(0, prod * 0.05)
    prod = prod.clip(10, 100)

    # --- Variáveis financeiras derivadas ---------------------------------------
    prod_total    = prod * area
    receita_total = prod_total * preco_saca
    custo_total   = area * custo_ha
    lucro         = receita_total - custo_total
    margem_pct    = (lucro / receita_total * 100).clip(-200, 100)

    df = pd.DataFrame({
        "area_ha":          area.round(1),
        "safra_anterior":   safra_anterior.round(1),
        "variedade":        variedade,
        "epoca":            epoca,
        "chuva_mm":         chuva.round(0),
        "temperatura_c":    temperatura.round(1),
        "deficit_hidrico":  deficit_hidrico.round(1),
        "geadas":           geadas,
        "fertilidade":      fertilidade,
        "calagem":          calagem,
        "pragas":           pragas,
        "preco_saca":       preco_saca.round(2),
        "custo_ha":         custo_ha.round(2),
        # targets
        "produtividade_sc_ha": prod.round(2),
        "producao_total_sc":   prod_total.round(0),
        "receita_total_brl":   receita_total.round(2),
        "lucro_brl":           lucro.round(2),
        "margem_pct":          margem_pct.round(2),
    })
    return df


if __name__ == "__main__":
    df = gerar_dataset(5_000)
    out = "safra_soja.csv"
    df.to_csv(out, index=False)
    print(f"Dataset gerado: {out}  ({len(df):,} linhas, {df.shape[1]} colunas)")
    print(df.describe().round(2).to_string())
