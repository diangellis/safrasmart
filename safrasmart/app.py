"""
SafraSmart — Previsão de Produtividade de Soja com Machine Learning
====================================================================
Aplicativo Streamlit principal.

Uso:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Garante imports do projeto independente de onde o app é chamado
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Página
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SafraSmart — Previsão de Soja",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS mínimo
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    .metric-card {
        background: #f8faf8;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border: 1px solid #e2ede4;
        text-align: center;
    }
    .metric-title { font-size: 0.78rem; color: #6b7280; margin-bottom: 4px; }
    .metric-value { font-size: 1.6rem; font-weight: 600; color: #1a3d20; }
    .metric-sub   { font-size: 0.72rem; color: #9ca3af; margin-top: 2px; }
    .tag-pos { background:#d1fae5; color:#065f46; border-radius:6px; padding:2px 8px; font-size:.75rem; }
    .tag-neg { background:#fee2e2; color:#991b1b; border-radius:6px; padding:2px 8px; font-size:.75rem; }
    .tag-neu { background:#f3f4f6; color:#374151; border-radius:6px; padding:2px 8px; font-size:.75rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers de carregamento com cache
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Preparando modelos…")
def _carregar_modelos():
    from models.treinar import carregar_modelos, treinar_todos, MODELS_DIR
    from data.gerar_dataset import gerar_dataset

    csv = ROOT / "data" / "safra_soja.csv"
    if not csv.exists():
        df = gerar_dataset(5_000)
        csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv, index=False)

    if not MODELS_DIR.exists() or not list(MODELS_DIR.glob("*.pkl")):
        treinar_todos(csv_path=csv, save=True)

    return carregar_modelos()


@st.cache_data(show_spinner=False)
def _carregar_dataset() -> pd.DataFrame:
    csv = ROOT / "data" / "safra_soja.csv"
    if not csv.exists():
        from data.gerar_dataset import gerar_dataset
        df = gerar_dataset(5_000)
        csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv, index=False)
    return pd.read_csv(csv)


# ---------------------------------------------------------------------------
# Sidebar — entradas
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/wheat.png", width=60)
    st.title("SafraSmart 🌱")
    st.caption("Previsão de safra de soja com ML + IA")
    st.divider()

    st.subheader("🌾 Propriedade & Plantio")
    area_ha       = st.number_input("Área plantada (ha)", 10, 10_000, 300, step=10)
    safra_ant     = st.number_input("Safra anterior (sc/ha)", 10.0, 100.0, 58.0, step=0.5)
    variedade     = st.selectbox("Variedade", ["rr", "intacta", "vmax", "convencional"],
                                  format_func=lambda x: {"rr":"RR (Roundup Ready)",
                                                          "intacta":"Intacta RR2 PRO",
                                                          "vmax":"VMAX",
                                                          "convencional":"Convencional"}[x])
    epoca         = st.selectbox("Época de plantio",
                                  ["ideal", "cedo", "tardio"],
                                  format_func=lambda x: {"ideal":"Ideal (novembro)",
                                                          "cedo":"Cedo (outubro)",
                                                          "tardio":"Tardio (dez–jan)"}[x])

    st.subheader("🌧️ Clima")
    chuva_mm      = st.slider("Precipitação acumulada (mm)", 200, 1400, 800, step=10)
    temperatura_c = st.slider("Temperatura média (°C)", 18.0, 36.0, 26.0, step=0.5)
    deficit       = st.slider("Déficit hídrico no florescimento (%)", 0, 60, 10)
    geadas        = st.select_slider("Geadas", [0,1,2,3],
                                      format_func=lambda x: ["Nenhuma","1","2","3+"][x])

    st.subheader("🧪 Solo & Nutrição")
    fertilidade   = st.select_slider("Fertilidade",
                                      [1,2,3,4,5],
                                      value=3,
                                      format_func=lambda x:
                                        {1:"Baixa",2:"Regular",3:"Boa",
                                         4:"Muito boa",5:"Excelente"}[x])
    calagem       = st.select_slider("Correção (calagem)",
                                      [0,1,2],
                                      value=1,
                                      format_func=lambda x:
                                        {0:"Não feita",1:"Parcial",2:"Completa"}[x])
    pragas        = st.select_slider("Manejo de pragas",
                                      [1,2,3],
                                      value=2,
                                      format_func=lambda x:
                                        {1:"Baixo",2:"Médio",3:"Alto"}[x])

    st.subheader("💰 Parâmetros Econômicos")
    preco_saca    = st.number_input("Preço da saca (R$)", 50.0, 400.0, 145.0, step=1.0)
    custo_ha      = st.number_input("Custo por ha (R$)", 1_000.0, 15_000.0, 4_200.0, step=100.0)

    st.divider()
    modelo_nome   = st.selectbox("Modelo de ML",
                                  ["RandomForest", "XGBoost",
                                   "GradientBoosting", "Ridge", "LinearRegression"],
                                  index=0)
    rodar         = st.button("🚀 Gerar Previsão", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Carregamento
# ---------------------------------------------------------------------------

with st.spinner("Carregando modelos (primeira execução pode demorar ~30s)…"):
    try:
        modelos = _carregar_modelos()
        modelos_ok = True
    except Exception as e:
        st.error(f"Erro ao carregar modelos: {e}")
        modelos_ok = False

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_prev, tab_comp, tab_imp, tab_dados, tab_sobre = st.tabs([
    "📊 Previsão", "🏆 Comparar Modelos", "🔍 Importância de Features",
    "📁 Dataset", "ℹ️ Sobre"
])

entrada = {
    "safra_anterior": safra_ant,
    "variedade":      variedade,
    "epoca":          epoca,
    "chuva_mm":       float(chuva_mm),
    "temperatura_c":  temperatura_c,
    "deficit_hidrico": float(deficit),
    "geadas":         int(geadas),
    "fertilidade":    int(fertilidade),
    "calagem":        int(calagem),
    "pragas":         int(pragas),
}

# ============================================================
# TAB 1 — Previsão
# ============================================================

with tab_prev:
    if not rodar:
        st.info("⬅️  Preencha os parâmetros na barra lateral e clique em **Gerar Previsão**.")
        st.stop()

    if not modelos_ok:
        st.error("Modelos não disponíveis. Verifique o ambiente.")
        st.stop()

    # --- Predição -----------------------------------------------------------
    from models.treinar import prever, FEATURE_COLS
    from utils.calculos import (calcular_financeiro, calcular_riscos,
                                 nivel_risco, curva_crescimento)
    from utils.ia_analise import analisar_safra

    with st.spinner("Calculando…"):
        pkl = ROOT / "models" / f"{modelo_nome}.pkl"
        if not pkl.exists():
            st.warning(f"Modelo '{modelo_nome}' não encontrado. Usando RandomForest.")
            modelo_nome = "RandomForest"

        resultado_ml = prever(entrada, modelo_nome=modelo_nome)

    prod     = resultado_ml["produtividade_sc_ha"]
    prod_inf = resultado_ml["intervalo_inferior"]
    prod_sup = resultado_ml["intervalo_superior"]
    var_pct  = round((prod / safra_ant - 1) * 100, 1) if safra_ant > 0 else 0

    fin    = calcular_financeiro(prod, area_ha, preco_saca, custo_ha)
    riscos = calcular_riscos(chuva_mm, deficit, geadas, temperatura_c,
                              fertilidade, calagem, pragas, fin["margem_pct"])
    curva  = curva_crescimento(prod, safra_ant)

    # --- Métricas principais -------------------------------------------------
    st.subheader("Resultado da Previsão")
    c1, c2, c3, c4 = st.columns(4)

    tag = "tag-pos" if var_pct >= 0 else "tag-neg"
    sinal = "+" if var_pct >= 0 else ""

    c1.markdown(f"""
    <div class="metric-card">
      <div class="metric-title">Produtividade prevista</div>
      <div class="metric-value">{prod:.1f} sc/ha</div>
      <div class="metric-sub"><span class="{tag}">{sinal}{var_pct}% vs anterior</span></div>
    </div>""", unsafe_allow_html=True)

    c2.markdown(f"""
    <div class="metric-card">
      <div class="metric-title">Produção total</div>
      <div class="metric-value">{int(fin['producao_total_sc']):,} sc</div>
      <div class="metric-sub">{area_ha} ha</div>
    </div>""", unsafe_allow_html=True)

    lucro_tag = "tag-pos" if fin["lucro_brl"] >= 0 else "tag-neg"
    c3.markdown(f"""
    <div class="metric-card">
      <div class="metric-title">Lucro estimado</div>
      <div class="metric-value">R$ {fin['lucro_brl']:,.0f}</div>
      <div class="metric-sub"><span class="{lucro_tag}">margem {fin['margem_pct']:.1f}%</span></div>
    </div>""", unsafe_allow_html=True)

    c4.markdown(f"""
    <div class="metric-card">
      <div class="metric-title">Ponto de equilíbrio</div>
      <div class="metric-value">{fin['ponto_eq_sc_ha']:.1f} sc/ha</div>
      <div class="metric-sub">Atual: {prod:.1f} · Meta: cobrir custos</div>
    </div>""", unsafe_allow_html=True)

    st.caption(f"Intervalo de confiança: {prod_inf:.1f} – {prod_sup:.1f} sc/ha  |  Modelo: {modelo_nome}")

    # --- Gráfico crescimento -------------------------------------------------
    st.divider()
    col_g, col_r = st.columns([3, 2])

    with col_g:
        st.subheader("Curva de crescimento fenológico")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=curva["semana"], y=curva["previsao_sc_ha"],
            name="Previsão atual", mode="lines+markers",
            line=dict(color="#2d7a46", width=2.5),
            fill="tozeroy", fillcolor="rgba(45,122,70,0.08)",
        ))
        fig.add_trace(go.Scatter(
            x=curva["semana"], y=curva["anterior_sc_ha"],
            name="Safra anterior", mode="lines",
            line=dict(color="#9ca3af", width=1.5, dash="dot"),
        ))
        fig.update_layout(
            height=320, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=-0.25),
            xaxis_title="Semana após plantio",
            yaxis_title="sc/ha acumulado",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Indicadores de risco")
        risco_labels = {
            "climatico": "Climático",
            "fitossanitario": "Fitossanitário",
            "economico": "Econômico",
            "solo": "Solo",
        }
        cores = {"Baixo":"#10b981","Moderado":"#f59e0b","Alto":"#f97316","Crítico":"#ef4444"}
        for k, v in riscos.items():
            nivel = nivel_risco(v)
            st.markdown(f"**{risco_labels[k]}** &nbsp; <span style='color:{cores[nivel]};font-size:.8rem'>{nivel}</span>", unsafe_allow_html=True)
            st.progress(v / 100)

    # --- Financeiro detalhado ------------------------------------------------
    st.divider()
    st.subheader("Análise financeira detalhada")
    fc1, fc2 = st.columns(2)

    with fc1:
        fin_df = pd.DataFrame({
            "Item": ["Receita total", "Custo total", "Lucro líquido"],
            "Valor (R$)": [fin["receita_total_brl"], fin["custo_total_brl"], fin["lucro_brl"]],
        })
        fig_fin = px.bar(
            fin_df, x="Item", y="Valor (R$)",
            color="Item",
            color_discrete_map={
                "Receita total": "#2d7a46",
                "Custo total":   "#dc2626",
                "Lucro líquido": "#1d4ed8",
            },
            height=280,
        )
        fig_fin.update_layout(showlegend=False, margin=dict(l=0,r=0,t=0,b=0))
        st.plotly_chart(fig_fin, use_container_width=True)

    with fc2:
        st.metric("Receita total",  f"R$ {fin['receita_total_brl']:,.2f}")
        st.metric("Custo total",    f"R$ {fin['custo_total_brl']:,.2f}")
        st.metric("Lucro líquido",  f"R$ {fin['lucro_brl']:,.2f}",
                   delta=f"{fin['margem_pct']:.1f}% margem")
        st.metric("Ponto de equilíbrio do preço",
                   f"R$ {fin['ponto_eq_sc_ha']:.2f}/saca")

    # --- Análise IA ----------------------------------------------------------
    st.divider()
    st.subheader("🤖 Análise do Agrônomo IA")

    with st.spinner("Consultando Claude…"):
        analise = analisar_safra(
            {**entrada, "area_ha": area_ha, "preco_saca": preco_saca, "custo_ha": custo_ha},
            resultado_ml,
        )

    st.info(analise)

# ============================================================
# TAB 2 — Comparação de modelos
# ============================================================

with tab_comp:
    st.subheader("Comparação de performance entre modelos")

    meta_path = ROOT / "models" / "metadata.json"
    if meta_path.exists():
        import json
        with open(meta_path) as f:
            meta = json.load(f)

        met_df = pd.DataFrame(meta["metricas"]).T.reset_index()
        met_df.columns = ["Modelo"] + list(met_df.columns[1:])

        st.dataframe(
            met_df.style.highlight_max(subset=["R²", "CV_R²"], color="#d1fae5")
                        .highlight_min(subset=["RMSE", "MAE", "MAPE_%"], color="#d1fae5"),
            use_container_width=True,
            hide_index=True,
        )

        fig_r2 = px.bar(
            met_df, x="Modelo", y="R²",
            color="R²", color_continuous_scale="Greens",
            title="R² por modelo (maior = melhor)",
            height=320,
        )
        st.plotly_chart(fig_r2, use_container_width=True)

        st.success(f"✅ Melhor modelo: **{meta['melhor_modelo']}**")
    else:
        st.info("Execute a previsão primeiro para treinar os modelos.")

# ============================================================
# TAB 3 — Importância de features
# ============================================================

with tab_imp:
    st.subheader("Importância das variáveis no modelo")
    imp_modelo = st.selectbox("Selecione o modelo", ["RandomForest", "GradientBoosting", "XGBoost"],
                               key="imp_sel")

    try:
        from models.treinar import importancias
        imp = importancias(imp_modelo)
        imp_df = imp.reset_index()
        imp_df.columns = ["Feature", "Importância"]

        fig_imp = px.bar(
            imp_df.head(15), y="Feature", x="Importância",
            orientation="h",
            color="Importância", color_continuous_scale="Greens",
            height=420, title=f"Top 15 features — {imp_modelo}",
        )
        fig_imp.update_layout(yaxis=dict(autorange="reversed"),
                               margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_imp, use_container_width=True)
    except Exception as e:
        st.warning(f"Modelo não disponível: {e}. Execute a previsão primeiro.")

# ============================================================
# TAB 4 — Dataset
# ============================================================

with tab_dados:
    st.subheader("Dataset de treino — primeiras 200 linhas")
    try:
        df = _carregar_dataset()
        st.dataframe(df.head(200), use_container_width=True)
        col_d1, col_d2, col_d3 = st.columns(3)
        col_d1.metric("Total de registros", f"{len(df):,}")
        col_d2.metric("Produtividade média", f"{df['produtividade_sc_ha'].mean():.1f} sc/ha")
        col_d3.metric("Lucro médio", f"R$ {df['lucro_brl'].mean():,.0f}")

        st.download_button(
            "⬇️  Baixar CSV completo",
            df.to_csv(index=False).encode(),
            file_name="safra_soja.csv",
            mime="text/csv",
        )
    except Exception as e:
        st.error(f"Erro ao carregar dataset: {e}")

# ============================================================
# TAB 5 — Sobre
# ============================================================

with tab_sobre:
    st.markdown("""
## SafraSmart — Previsão de Produtividade de Soja

### O que é
Sistema de previsão de safra baseado em **Machine Learning** que combina variáveis
agronômicas, climáticas e econômicas para estimar a produtividade final (sc/ha) e
os resultados financeiros da safra de soja.

### Modelos implementados
| Modelo | Tipo |
|--------|------|
| LinearRegression | Regressão linear (baseline) |
| Ridge | Regressão com regularização L2 |
| RandomForest | Ensemble de árvores de decisão |
| GradientBoosting | Boosting (scikit-learn) |
| XGBoost | Extreme Gradient Boosting |

### Variáveis de entrada
- Área, variedade, época de plantio, safra anterior
- Precipitação, temperatura, déficit hídrico, geadas
- Fertilidade, calagem, manejo de pragas
- Preço esperado e custo de produção

### Dados
O dataset é gerado sinteticamente com base em relações agronômicas
documentadas pela **Embrapa Soja** e **CONAB**.
Para uso em produção, substitua pelo seu histórico real.

### Integração com IA
A análise narrativa usa o modelo **Claude (Anthropic)** para gerar
recomendações agronômicas em linguagem natural.
Configure `ANTHROPIC_API_KEY` para ativar.

### Tecnologias
`Python 3.10+` · `scikit-learn` · `XGBoost` · `Streamlit` · `Plotly` · `Anthropic`

---
*Projeto educacional. Não substitui consultoria agronômica profissional.*
    """)
