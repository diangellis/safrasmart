"""
utils/calculos.py
=================
Cálculos financeiros, indicadores de risco e curva fenológica.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def calcular_financeiro(produt_sc_ha: float, area_ha: float,
                         preco_saca: float, custo_ha: float) -> dict:
    producao = produt_sc_ha * area_ha
    receita  = producao * preco_saca
    custo    = area_ha * custo_ha
    lucro    = receita - custo
    margem   = round(lucro / receita * 100, 1) if receita > 0 else 0.0
    ponto_eq = round(custo_ha / preco_saca, 1) if preco_saca > 0 else 0.0
    return {
        "producao_sc":    round(producao, 0),
        "receita_brl":    round(receita, 2),
        "custo_brl":      round(custo, 2),
        "lucro_brl":      round(lucro, 2),
        "margem_pct":     margem,
        "ponto_eq_sc_ha": ponto_eq,
    }


def calcular_riscos(chuva_mm: float, temperatura_c: float,
                    deficit_hidrico: float, geadas: int,
                    fertilidade: int, manejo_pragas: int,
                    margem_pct: float) -> dict:
    """
    Retorna scores de risco (0=mínimo, 100=máximo) para 4 dimensões.

    Parâmetros:
        chuva_mm        : precipitação total esperada no ciclo (mm)
        temperatura_c   : temperatura média esperada (°C)
        deficit_hidrico : % de déficit hídrico no florescimento
        geadas          : número de geadas no ciclo (0–3)
        fertilidade     : nível de fertilidade do solo (1=baixa … 5=excelente)
        manejo_pragas   : nível de manejo fitossanitário (1=baixo … 3=alto)
        margem_pct      : margem financeira calculada (%)
    """
    # --- Climático ---
    # Ideal soja: 700–1200 mm/ciclo; penaliza excesso e déficit
    ideal_chuva = 950
    r_chuva   = min(40, abs(chuva_mm - ideal_chuva) / ideal_chuva * 50)
    r_deficit = min(30, deficit_hidrico * 0.6)    # déficit no florescimento é crítico
    r_geadas  = min(30, geadas * 10)              # cada geada = 10 pts
    r_temp    = max(0, (temperatura_c - 30) * 4)  # acima de 30°C prejudica
    r_temp   += max(0, (16 - temperatura_c) * 3)  # abaixo de 16°C prejudica
    climatico = int(min(100, r_chuva + r_deficit + r_geadas + r_temp))

    # --- Fitossanitário ---
    # manejo_pragas: 1=baixo(ruim), 2=médio, 3=alto(bom) → inverte para risco
    # fertilidade:  1=baixa(ruim) … 5=excelente(bom) → inverte para risco
    r_pragas = (3 - manejo_pragas) * 25   # 0, 25 ou 50
    r_solo_f = (5 - fertilidade)  * 8    # 0, 8, 16, 24 ou 32
    fitoss   = int(min(100, r_pragas + r_solo_f))

    # --- Econômico ---
    # margem negativa = risco crítico; margem >40% = risco baixo
    economico = int(min(100, max(0, 50 - margem_pct)))

    # --- Solo ---
    solo = int(min(100, (5 - fertilidade) * 18))  # 0 a 72

    return {
        "Climático":      climatico,
        "Fitossanitário": fitoss,
        "Econômico":      economico,
        "Solo":           solo,
    }


def nivel_risco(score: int) -> tuple[str, str]:
    """Retorna (label, cor_hex) para um score de risco."""
    if score < 25:  return "Baixo",    "#22c55e"
    if score < 50:  return "Moderado", "#f59e0b"
    if score < 75:  return "Alto",     "#f97316"
    return               "Crítico",   "#ef4444"


# Curva de acúmulo de produtividade por estágio fenológico (% do total)
_CURVA_PCT = np.array([0, 2, 6, 12, 22, 35, 52, 72, 90, 100]) / 100.0
_ESTAGIOS  = [
    "Germinação", "Emergência", "V2", "V4", "V6",
    "R1 – Floração", "R3 – Vagem", "R5 – Enchimento", "R7 – Maturação", "R8 – Colheita"
]

def curva_crescimento(produt_final: float, produt_anterior: float) -> pd.DataFrame:
    """Gera curva de desenvolvimento fenológico em 10 pontos (0–18 semanas)."""
    semanas = np.linspace(0, 18, len(_CURVA_PCT)).astype(int)
    return pd.DataFrame({
        "semana":   semanas,
        "estagio":  _ESTAGIOS,
        "previsao": np.round(_CURVA_PCT * produt_final,   2),
        "anterior": np.round(_CURVA_PCT * produt_anterior, 2),
    })
