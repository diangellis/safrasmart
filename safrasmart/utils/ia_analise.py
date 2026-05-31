"""
Integração com a API da Anthropic (Claude) para geração de análise
agronômica em linguagem natural.
"""

from __future__ import annotations

import os

try:
    import anthropic
    _ANTHROPIC_OK = True
except ImportError:
    _ANTHROPIC_OK = False


_SYSTEM_PROMPT = """Você é um agrônomo especialista em soja no Brasil, com experiência em
Cerrado, Sul e Matopiba. Sua função é fornecer análises claras, diretas e práticas
para agricultores — sem jargão excessivo, mas com precisão técnica.
Responda sempre em português brasileiro."""


def analisar_safra(dados: dict, resultado_ml: dict) -> str:
    """
    Gera uma análise narrativa da safra com base nos dados de entrada
    e no resultado do modelo de ML.

    Retorna a análise como string (ou mensagem de erro amigável).
    """
    if not _ANTHROPIC_OK:
        return (
            "⚠️  Biblioteca `anthropic` não instalada. "
            "Execute: pip install anthropic"
        )

    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        return (
            "⚠️  Variável de ambiente ANTHROPIC_API_KEY não definida. "
            "Configure-a para ativar a análise por IA."
        )

    var_labels  = {"convencional": "Convencional", "rr": "RR (Roundup Ready)",
                   "intacta": "Intacta RR2 PRO", "vmax": "VMAX"}
    epoc_labels = {"cedo": "início (outubro)", "ideal": "ideal (novembro)",
                   "tardio": "tardio (dezembro-janeiro)"}
    fert_labels = {1: "baixa", 2: "regular", 3: "boa", 4: "muito boa", 5: "excelente"}
    prag_labels = {1: "baixo investimento", 2: "manejo médio", 3: "alto investimento"}
    cal_labels  = {0: "não realizada", 1: "parcial", 2: "completa"}
    geada_labels = {0: "nenhuma", 1: "1 geada", 2: "2 geadas", 3: "3 ou mais geadas"}

    prod    = resultado_ml["produtividade_sc_ha"]
    ant     = dados["safra_anterior"]
    var_pct = round((prod / ant - 1) * 100, 1) if ant > 0 else 0
    sinal   = "+" if var_pct >= 0 else ""

    prompt = f"""Com base nos dados abaixo, forneça uma análise agronômica objetiva da safra de soja.

DADOS DA LAVOURA
- Área: {dados['area_ha']} ha
- Variedade: {var_labels.get(dados['variedade'], dados['variedade'])}
- Época de plantio: {epoc_labels.get(dados['epoca'], dados['epoca'])}
- Safra anterior: {ant} sc/ha
- Precipitação acumulada: {dados['chuva_mm']} mm
- Temperatura média: {dados['temperatura_c']} °C
- Déficit hídrico no florescimento: {dados['deficit_hidrico']} %
- Geadas: {geada_labels.get(dados['geadas'], dados['geadas'])}
- Fertilidade do solo: {fert_labels.get(dados['fertilidade'], dados['fertilidade'])}
- Correção de solo (calagem): {cal_labels.get(dados['calagem'], dados['calagem'])}
- Manejo de pragas: {prag_labels.get(dados['pragas'], dados['pragas'])}
- Preço esperado: R$ {dados['preco_saca']}/saca
- Custo por hectare: R$ {dados['custo_ha']}

RESULTADO DO MODELO ML
- Produtividade prevista: {prod} sc/ha  ({sinal}{var_pct}% vs safra anterior)
- Intervalo: {resultado_ml.get('intervalo_inferior', '—')} – {resultado_ml.get('intervalo_superior', '—')} sc/ha
- Modelo: {resultado_ml.get('modelo_usado', '—')}

ESTRUTURA DA RESPOSTA
1. Avaliação geral do cenário (2–3 frases)
2. Principais fatores positivos (máx. 2 itens)
3. Principais riscos / pontos de atenção (máx. 2 itens)
4. Recomendação prática para maximizar resultado

Use linguagem técnica, mas acessível. Máximo 220 palavras."""

    try:
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=600,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    except anthropic.AuthenticationError:
        return "⚠️  Chave de API inválida. Verifique ANTHROPIC_API_KEY."
    except anthropic.RateLimitError:
        return "⚠️  Limite de requisições atingido. Tente novamente em alguns instantes."
    except Exception as exc:  # noqa: BLE001
        return f"⚠️  Erro ao consultar a IA: {exc}"
