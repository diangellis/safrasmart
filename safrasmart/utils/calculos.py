"""
Funções utilitárias: cálculos financeiros, indicadores de risco
e geração de curva de crescimento fenológico.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Financeiro
# ---------------------------------------------------------------------------

def calcular_financeiro(
    produtividade_sc_ha: float,
    area_ha: float,
    preco_saca: float,
    custo_ha: float,
) -> dict[str, float]:
    """Calcula os principais indicadores financeiros da safra."""
    producao_total = produtividade_sc_ha * area_ha
    receita_total  = producao_total * preco_saca
    custo_total    = area_ha * custo_ha
    lucro          = receita_total - custo_total
    margem_pct     = (lucro / receita_total * 100) if receita_total > 0 else 0.0
    ponto_eq_sc_ha = custo_ha / preco_saca if preco_saca > 0 else 0.0

    return {
        "producao_total_sc":  round(producao_total, 0),
        "receita_total_brl":  round(receita_total, 2),
        "custo_total_brl":    round(custo_total, 2),
        "lucro_brl":          round(lucro, 2),
        "margem_pct":         round(margem_pct, 2),
        "ponto_eq_sc_ha":     round(ponto_eq_sc_ha, 2),
    }


def ponto_equilibrio_preco(custo_ha: float, produtividade_sc_ha: float) -> float:
    """Preço mínimo da saca para cobrir custos."""
    if produtividade_sc_ha <= 0:
        return 0.0
    return round(custo_ha / produtividade_sc_ha, 2)


# ---------------------------------------------------------------------------
# Indicadores de risco (0–100)
# ---------------------------------------------------------------------------

def calcular_riscos(
    chuva_mm: float,
    deficit_hidrico: float,
    geadas: int,
    temperatura_c: float,
    fertilidade: int,
    calagem: int,
    pragas: int,
    margem_pct: float,
) -> dict[str, int]:
    """
    Retorna um dict de riscos (0 = mínimo, 100 = máximo) para:
      - climatico
      - fitossanitario
      - economico
      - solo
    """
    # --- Risco climático ---
    r_chuva  = min(50, abs(chuva_mm - 800) / 800 * 50)
    r_deficit = deficit_hidrico * 0.6
    r_geadas  = geadas * 15
    r_temp    = max(0, (temperatura_c - 30) * 3) + max(0, (22 - temperatura_c) * 2)
    climatico = int(min(100, r_chuva + r_deficit + r_geadas + r_temp))

    # --- Risco fitossanitário ---
    fitoss = int(min(100, (4 - pragas) * 20 + (5 - fertilidade) * 4))

    # --- Risco econômico ---
    economico = int(min(100, max(0, 60 - margem_pct)))

    # --- Qualidade do solo (invertido: risco = baixa qualidade) ---
    solo = int(min(100, (5 - fertilidade) * 12 + (2 - calagem) * 14))

    return {
        "climatico":       climatico,
        "fitossanitario":  fitoss,
        "economico":       economico,
        "solo":            solo,
    }


def nivel_risco(score: int) -> str:
    """Converte score numérico em categoria textual."""
    if score < 25:
        return "Baixo"
    if score < 50:
        return "Moderado"
    if score < 75:
        return "Alto"
    return "Crítico"


# ---------------------------------------------------------------------------
# Curva de crescimento fenológico
# ---------------------------------------------------------------------------

# Estágios fenológicos da soja (escala simplificada)
ESTAGIOS = [
    (0,  "Germinação"),
    (7,  "Emergência"),
    (14, "V2"),
    (21, "V4"),
    (28, "V6"),
    (35, "R1 – Floração"),
    (49, "R3 – Vagem"),
    (63, "R5 – Enchimento"),
    (84, "R7 – Maturação"),
    (105, "R8 – Colheita"),
]

# Acúmulo de produtividade relativa por semana (% da produção final)
_CURVA_BASE = np.array([0, 2, 6, 12, 22, 35, 52, 72, 90, 100]) / 100.0


def curva_crescimento(
    produtividade_final: float,
    safra_anterior: float,
    n_pontos: int = 10,
) -> pd.DataFrame:
    """
    Gera uma tabela com a evolução semanal estimada da produtividade acumulada.

    Retorna
    -------
    DataFrame com colunas: semana, estagio, previsao_sc_ha, anterior_sc_ha
    """
    semanas = np.linspace(0, 16, n_pontos)
    t_norm  = semanas / semanas[-1]

    # Interpolação na curva fenológica
    pontos_ref = np.linspace(0, 1, len(_CURVA_BASE))
    curva_interp = np.interp(t_norm, pontos_ref, _CURVA_BASE)

    prev  = np.round(curva_interp * produtividade_final, 2)
    ant   = np.round(curva_interp * safra_anterior, 2)

    estagios_idx = np.linspace(0, len(ESTAGIOS) - 1, n_pontos).astype(int)
    estagios_str = [ESTAGIOS[i][1] for i in estagios_idx]

    return pd.DataFrame({
        "semana":        semanas.round(0).astype(int),
        "estagio":       estagios_str,
        "previsao_sc_ha": prev,
        "anterior_sc_ha": ant,
    })


# ---------------------------------------------------------------------------
# Sensibilidade (análise what-if)
# ---------------------------------------------------------------------------

def analise_sensibilidade(
    entrada_base: dict,
    prever_fn,
    variaveis: list[str] | None = None,
    delta_pct: float = 0.10,
) -> pd.DataFrame:
    """
    Analisa o impacto de variações de ±10 % em cada variável numérica.

    Parâmetros
    ----------
    entrada_base : dict    Entrada padrão do usuário.
    prever_fn    : callable  Função prever(entrada) → dict com 'produtividade_sc_ha'.
    variaveis    : list   Subset de variáveis; None = todas numéricas.
    delta_pct    : float  Variação relativa (padrão 10 %).

    Retorna DataFrame com colunas: variavel, delta, variacao_sc_ha, impacto_pct.
    """
    if variaveis is None:
        variaveis = [
            "safra_anterior", "chuva_mm", "temperatura_c",
            "deficit_hidrico", "geadas", "fertilidade", "calagem", "pragas",
        ]

    base_pred = prever_fn(entrada_base)["produtividade_sc_ha"]
    rows = []

    for var in variaveis:
        val_orig = entrada_base.get(var)
        if val_orig is None or not isinstance(val_orig, (int, float)):
            continue

        for sinal, label in [(1, f"+{int(delta_pct*100)}%"),
                              (-1, f"-{int(delta_pct*100)}%")]:
            nova_entrada = dict(entrada_base)
            nova_entrada[var] = val_orig * (1 + sinal * delta_pct)
            novo_pred = prever_fn(nova_entrada)["produtividade_sc_ha"]
            variacao  = novo_pred - base_pred
            impacto   = variacao / base_pred * 100 if base_pred else 0
            rows.append({
                "variavel":       var,
                "delta":          label,
                "variacao_sc_ha": round(variacao, 3),
                "impacto_pct":    round(impacto, 2),
            })

    return pd.DataFrame(rows)
