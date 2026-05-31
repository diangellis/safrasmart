"""
SafraSmart — Previsão de Produtividade de Soja com Machine Learning
===================================================================
Fonte dos dados: CONAB Séries Históricas (2000–2023) + INMET Normais Climatológicas

Uso:
    streamlit run app.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SafraSmart — Previsão de Soja",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.card {
    background: #f0f7f0; border: 1px solid #d1e7d1;
    border-radius: 10px; padding: 14px 16px; text-align: center;
}
.card-title { font-size:.75rem; color:#4a7a4a; margin-bottom:4px; font-weight:500; }
.card-value { font-size:1.55rem; font-weight:700; color:#1a3d1a; line-height:1.2; }
.card-sub   { font-size:.72rem; color:#6a9a6a; margin-top:3px; }
.tag-pos { background:#dcfce7; color:#15803d; border-radius:5px; padding:1px 7px; font-size:.75rem; font-weight:600; }
.tag-neg { background:#fee2e2; color:#b91c1c; border-radius:5px; padding:1px 7px; font-size:.75rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
CLIMA_DEFAULTS = {
    "MT":(26.2,1850,72), "GO":(24.8,1550,68), "MS":(24.1,1400,70),
    "PR":(20.3,1650,74), "RS":(18.7,1450,76), "SC":(17.9,1600,78),
    "BA":(23.4, 900,58), "TO":(27.1,1600,70), "MG":(21.6,1300,68), "SP":(20.8,1350,70),
}
REGIAO_MAP = {
    "MT":"Centro-Oeste","GO":"Centro-Oeste","MS":"Centro-Oeste",
    "PR":"Sul","RS":"Sul","SC":"Sul",
    "BA":"Nordeste","TO":"Norte","MG":"Sudeste","SP":"Sudeste",
}
# Média histórica de area_relativa por estado (proxy para novos estados)
AREA_REL_MEDIA = {
    "MT":0.642,"GO":0.617,"MS":0.593,
    "PR":0.790,"RS":0.786,"SC":0.750,
    "BA":0.562,"TO":0.505,"MG":0.600,"SP":0.650,
}

# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Carregando modelos (só na primeira vez, ~30s)…")
def _inicializar():
    from data.dados_conab import salvar_se_necessario
    from models.treinar import treinar_todos, MODELS_DIR
    csv = ROOT / "data" / "dataset_completo.csv"
    salvar_se_necessario(csv)
    if not MODELS_DIR.exists() or not list(MODELS_DIR.glob("*.pkl")):
        treinar_todos(csv_path=csv, save=True)
    from models.treinar import carregar_modelos
    return carregar_modelos()

@st.cache_data(show_spinner=False)
def _dataset() -> pd.DataFrame:
    csv = ROOT / "data" / "dataset_completo.csv"
    if not csv.exists():
        from data.dados_conab import salvar_se_necessario
        salvar_se_necessario(csv)
    return pd.read_csv(csv)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌱 SafraSmart")
    st.caption("Previsão de safra de soja com ML · Dados: CONAB 2000–2023")
    st.divider()

    st.subheader("📍 Localização")
    estado = st.selectbox("Estado", list(CLIMA_DEFAULTS.keys()), index=0)
    regiao = REGIAO_MAP.get(estado, "Centro-Oeste")
    st.caption(f"Região: {regiao}")

    st.subheader("🌾 Histórico de produtividade")
    safra_lag1 = st.number_input("Safra do ano passado (sc/ha)",  10.0, 100.0, 58.0, 0.5,
                                   help="Produtividade real da última safra colhida")
    safra_lag2 = st.number_input("Safra de 2 anos atrás (sc/ha)", 10.0, 100.0, 55.0, 0.5)
    media_movel = round((safra_lag1 + safra_lag2) / 2, 2)

    st.subheader("🌧️ Clima esperado na safra")
    td, cd, ud = CLIMA_DEFAULTS.get(estado, (24.0,1500,70))
    temperatura = st.slider("Temperatura média anual (°C)", 15.0, 35.0, float(td), 0.5)
    chuva       = st.slider("Precipitação total no ciclo (mm)", 400, 2500, int(cd), 50,
                             help="700–1200 mm é a faixa ideal para soja")
    umidade     = st.slider("Umidade relativa média (%)", 40, 90, int(ud))

    st.subheader("🧪 Manejo")
    fertilidade   = st.select_slider("Fertilidade do solo", [1,2,3,4,5], value=3,
                                      format_func=lambda x:{1:"Baixa",2:"Regular",3:"Boa",
                                                             4:"Muito boa",5:"Excelente"}[x])
    manejo_pragas = st.select_slider("Manejo fitossanitário", [1,2,3], value=2,
                                      format_func=lambda x:{1:"Baixo",2:"Médio",3:"Alto"}[x])
    deficit       = st.slider("Déficit hídrico no florescimento (%)", 0, 60, 10,
                               help="% de déficit durante R1–R3; estágio mais sensível da soja")
    geadas        = st.select_slider("Geadas no ciclo", [0,1,2,3], value=0,
                                      format_func=lambda x:["Nenhuma","1","2","3+"][x])

    st.subheader("💰 Financeiro")
    area_ha    = st.number_input("Área plantada (ha)", 10.0, 500_000.0, 300.0, 10.0)
    preco_saca = st.number_input("Preço esperado da saca (R$)", 50.0, 500.0, 145.0, 5.0)
    custo_ha   = st.number_input("Custo de produção por ha (R$)", 1_000.0, 15_000.0, 4_200.0, 100.0)

    st.divider()
    from models.treinar import modelos_disponiveis
    lista_modelos = modelos_disponiveis() or ["RandomForest","GradientBoosting","Ridge","LinearRegression"]
    modelo_nome = st.selectbox("Modelo de ML", lista_modelos,
                                index=lista_modelos.index("GradientBoosting")
                                      if "GradientBoosting" in lista_modelos else 0)
    ano_ref = st.slider("Ano da previsão", 2024, 2030, 2024)
    rodar   = st.button("🚀 Gerar Previsão", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Inicialização
# ---------------------------------------------------------------------------
try:
    _inicializar()
    modelos_ok = True
except Exception as e:
    st.error(f"Erro ao inicializar modelos: {e}")
    modelos_ok = False

# Entrada para o modelo — area_relativa usa média histórica do estado (escala correta)
entrada = {
    "produt_lag1":         safra_lag1,
    "produt_lag2":         safra_lag2,
    "media_movel_3a":      media_movel,
    "tendencia":           ano_ref - 2000,
    "area_relativa":       AREA_REL_MEDIA.get(estado, 0.65),
    "temperatura_media_c": temperatura,
    "chuva_anual_mm":      float(chuva),
    "umidade_media_pct":   float(umidade),
    "regiao":              regiao,
}

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_prev, tab_comp, tab_imp, tab_dados, tab_sobre = st.tabs([
    "📊 Previsão", "🏆 Comparar Modelos",
    "🔍 Importância de Features", "📁 Dataset", "ℹ️ Sobre",
])

# ============================================================
# TAB 1 — PREVISÃO
# ============================================================
with tab_prev:
    if not rodar:
        st.info("⬅️ Preencha os parâmetros na barra lateral e clique em **Gerar Previsão**.")
        st.stop()

    if not modelos_ok:
        st.error("Modelos não disponíveis. Verifique o ambiente.")
        st.stop()

    from models.treinar import prever
    from utils.calculos import calcular_financeiro, calcular_riscos, nivel_risco, curva_crescimento

    with st.spinner("Calculando previsão…"):
        resultado = prever(entrada, modelo_nome)

    prod     = resultado["produtividade_sc_ha"]
    prod_inf = resultado["intervalo_inferior"]
    prod_sup = resultado["intervalo_superior"]
    var_pct  = round((prod / safra_lag1 - 1) * 100, 1) if safra_lag1 > 0 else 0.0
    fin      = calcular_financeiro(prod, area_ha, preco_saca, custo_ha)
    riscos   = calcular_riscos(float(chuva), temperatura, float(deficit),
                                int(geadas), int(fertilidade), int(manejo_pragas),
                                fin["margem_pct"])
    curva    = curva_crescimento(prod, safra_lag1)

    # --- Cards principais ---
    st.subheader("Resultado da Previsão")
    c1, c2, c3, c4 = st.columns(4)
    sinal   = "+" if var_pct >= 0 else ""
    tag_var = "tag-pos" if var_pct >= 0 else "tag-neg"
    tag_luc = "tag-pos" if fin["lucro_brl"] >= 0 else "tag-neg"
    tag_eq  = "tag-pos" if prod >= fin["ponto_eq_sc_ha"] else "tag-neg"

    c1.markdown(f"""<div class="card">
        <div class="card-title">Produtividade prevista</div>
        <div class="card-value">{prod:.1f} sc/ha</div>
        <div class="card-sub"><span class="{tag_var}">{sinal}{var_pct}% vs ano anterior</span></div>
    </div>""", unsafe_allow_html=True)
    c2.markdown(f"""<div class="card">
        <div class="card-title">Produção total estimada</div>
        <div class="card-value">{int(fin['producao_sc']):,} sc</div>
        <div class="card-sub">{area_ha:,.0f} ha · {estado}</div>
    </div>""", unsafe_allow_html=True)
    c3.markdown(f"""<div class="card">
        <div class="card-title">Lucro estimado</div>
        <div class="card-value">R$ {fin['lucro_brl']:,.0f}</div>
        <div class="card-sub"><span class="{tag_luc}">margem {fin['margem_pct']:.1f}%</span></div>
    </div>""", unsafe_allow_html=True)
    c4.markdown(f"""<div class="card">
        <div class="card-title">Ponto de equilíbrio</div>
        <div class="card-value">{fin['ponto_eq_sc_ha']:.1f} sc/ha</div>
        <div class="card-sub"><span class="{tag_eq}">Previsão: {prod:.1f} sc/ha</span></div>
    </div>""", unsafe_allow_html=True)

    st.caption(
        f"Intervalo de confiança: **{prod_inf:.1f} – {prod_sup:.1f} sc/ha** · "
        f"Modelo: {modelo_nome} · {regiao} · {ano_ref}"
    )

    st.divider()

    try:
        import plotly.graph_objects as go
        import plotly.express as px

        # --- Histórico + Riscos ---
        col_hist, col_risco = st.columns([3, 2])

        with col_hist:
            df_hist = _dataset()
            df_est  = df_hist[df_hist["estado"] == estado].sort_values("ano")
            if not df_est.empty:
                st.subheader(f"Histórico de produtividade — {estado}")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_est["ano"], y=df_est["produt_sc_ha"],
                    name="Histórico real", mode="lines+markers",
                    line=dict(color="#2d7a46", width=2), marker=dict(size=5),
                    fill="tozeroy", fillcolor="rgba(45,122,70,0.07)",
                ))
                fig.add_trace(go.Scatter(
                    x=[ano_ref], y=[prod], name=f"Previsão {ano_ref}",
                    mode="markers", marker=dict(color="#f59e0b", size=13, symbol="star"),
                ))
                fig.add_hrect(y0=prod_inf, y1=prod_sup,
                              fillcolor="rgba(245,158,11,0.1)", line_width=0,
                              annotation_text="Intervalo", annotation_position="top left")
                fig.update_layout(
                    height=300, margin=dict(l=0,r=0,t=10,b=0),
                    legend=dict(orientation="h", y=-0.3),
                    xaxis_title="Ano", yaxis_title="sc/ha",
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, use_container_width=True)

        with col_risco:
            st.subheader("Indicadores de risco")
            for nome_r, score in riscos.items():
                label, cor = nivel_risco(score)
                st.markdown(
                    f"**{nome_r}** &nbsp;"
                    f"<span style='color:{cor};font-size:.8rem;font-weight:600'>"
                    f"{label} ({score}/100)</span>",
                    unsafe_allow_html=True
                )
                st.progress(score / 100)

        st.divider()

        # --- Curva fenológica + Financeiro ---
        col_curva, col_fin = st.columns([3, 2])

        with col_curva:
            st.subheader("Curva de crescimento fenológico")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=curva["semana"], y=curva["previsao"],
                name="Previsão atual", mode="lines+markers",
                line=dict(color="#2d7a46", width=2.5),
                fill="tozeroy", fillcolor="rgba(45,122,70,0.08)",
            ))
            fig2.add_trace(go.Scatter(
                x=curva["semana"], y=curva["anterior"],
                name="Ano anterior", mode="lines",
                line=dict(color="#9ca3af", width=1.5, dash="dot"),
            ))
            for _, row in curva.iterrows():
                if row["estagio"] in ("R1 – Floração","R5 – Enchimento","R8 – Colheita"):
                    fig2.add_annotation(
                        x=row["semana"], y=row["previsao"], text=row["estagio"],
                        showarrow=True, arrowhead=1, ax=0, ay=-32, font=dict(size=10),
                    )
            fig2.update_layout(
                height=300, margin=dict(l=0,r=0,t=10,b=0),
                legend=dict(orientation="h", y=-0.3),
                xaxis_title="Semana após plantio", yaxis_title="sc/ha acumulado",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig2, use_container_width=True)

        with col_fin:
            st.subheader("Detalhamento financeiro")
            st.metric("Receita total",     f"R$ {fin['receita_brl']:,.0f}")
            st.metric("Custo total",       f"R$ {fin['custo_brl']:,.0f}")
            st.metric("Lucro líquido",     f"R$ {fin['lucro_brl']:,.0f}",
                       delta=f"{fin['margem_pct']:.1f}% margem")
            st.metric("Ponto de equilíbrio", f"{fin['ponto_eq_sc_ha']:.1f} sc/ha",
                       delta=f"Previsão {prod:.1f} sc/ha",
                       delta_color="normal" if prod >= fin["ponto_eq_sc_ha"] else "inverse")

        # --- Comparativo estadual ---
        st.divider()
        df_est2 = _dataset()
        df_est2 = df_est2[df_est2["estado"] == estado]
        if not df_est2.empty:
            st.subheader(f"Comparativo com histórico — {estado}")
            media_h = df_est2["produt_sc_ha"].mean()
            max_h   = df_est2["produt_sc_ha"].max()
            min_h   = df_est2["produt_sc_ha"].min()
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("Sua previsão",     f"{prod:.1f} sc/ha")
            cc2.metric("Média histórica",  f"{media_h:.1f} sc/ha",
                        delta=f"{prod - media_h:+.1f} sc/ha")
            cc3.metric("Máxima histórica", f"{max_h:.1f} sc/ha")
            cc4.metric("Mínima histórica", f"{min_h:.1f} sc/ha")

    except ImportError:
        st.warning("Instale plotly: `pip install plotly`")
        st.json(resultado); st.json(fin)


# ============================================================
# TAB 2 — COMPARAR MODELOS
# ============================================================
with tab_comp:
    st.subheader("Comparação de performance entre modelos")
    st.caption("Treinado com dados reais CONAB 2000–2023 · 80% treino / 20% teste · sem data leakage")

    meta_path = ROOT / "models" / "metadata.json"
    if not meta_path.exists():
        st.info("Clique em **Gerar Previsão** para treinar os modelos.")
    else:
        try:
            meta     = json.loads(meta_path.read_text(encoding="utf-8"))
            met_df   = pd.DataFrame(meta["metricas"]).rename(columns={
                "R2":"R²","CV_R2":"CV R²","RMSE":"RMSE (sc/ha)","MAE":"MAE (sc/ha)","MAPE":"MAPE (%)"
            })
            cols     = [c for c in ["Modelo","R²","CV R²","RMSE (sc/ha)","MAE (sc/ha)","MAPE (%)"]
                        if c in met_df.columns]
            met_df   = met_df[cols]

            def _hl(s):
                best = s == s.max() if s.name in ["R²","CV R²"] else s == s.min()
                return ["background-color:#d1fae5;font-weight:bold" if v else "" for v in best]

            num_cols = [c for c in ["R²","CV R²","RMSE (sc/ha)","MAE (sc/ha)","MAPE (%)"]
                        if c in met_df.columns]
            st.dataframe(met_df.style.apply(_hl, subset=num_cols),
                         use_container_width=True, hide_index=True)

            try:
                import plotly.express as px
                fig = px.bar(met_df, x="Modelo", y="R²", color="R²",
                             color_continuous_scale="Greens", text_auto=".3f",
                             title="R² por modelo (quanto mais próximo de 1.0, melhor)", height=320)
                fig.update_layout(margin=dict(l=0,r=0,t=40,b=0),
                                   plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                pass

            st.success(f"✅ Melhor modelo: **{meta.get('melhor_modelo','—')}**")

            if not meta.get("xgboost_disponivel", True):
                st.info("💡 XGBoost não instalado. Para ativar: `pip install xgboost` e reinicie.")

            with st.expander("O que significam essas métricas?"):
                st.markdown("""
| Métrica | Descrição | Melhor |
|---------|-----------|--------|
| **R²** | Proporção da variação dos dados que o modelo explica (0–1) | Próximo de 1.0 |
| **CV R²** | R² em validação cruzada — avaliação mais robusta | Próximo de 1.0 |
| **RMSE** | Erro quadrático médio em sc/ha | Menor |
| **MAE** | Erro absoluto médio em sc/ha | Menor |
| **MAPE** | Erro percentual médio | Menor |
                """)
        except Exception as e:
            st.error(f"Erro: {e}")


# ============================================================
# TAB 3 — IMPORTÂNCIA DE FEATURES
# ============================================================
with tab_imp:
    st.subheader("Quais variáveis mais influenciam a previsão?")

    modelos_tree = [m for m in (modelos_disponiveis() or [])
                    if m in ["RandomForest","GradientBoosting","XGBoost"]]
    if not modelos_tree:
        st.info("Clique em **Gerar Previsão** para treinar os modelos.")
    else:
        sel = st.selectbox("Modelo", modelos_tree, key="imp_sel")
        try:
            from models.treinar import importancias
            imp = importancias(sel).reset_index()
            imp.columns = ["Feature","Importância"]
            imp["Feature"] = imp["Feature"].replace({
                "produt_lag1":         "Produtividade ano anterior",
                "produt_lag2":         "Produtividade 2 anos atrás",
                "media_movel_3a":      "Média móvel 3 anos (passados)",
                "tendencia":           "Tendência tecnológica (ano)",
                "area_relativa":       "Área plantada relativa",
                "temperatura_media_c": "Temperatura média",
                "chuva_anual_mm":      "Precipitação anual",
                "umidade_media_pct":   "Umidade relativa",
            })
            try:
                import plotly.express as px
                fig = px.bar(imp.head(12), y="Feature", x="Importância",
                             orientation="h", color="Importância",
                             color_continuous_scale="Greens",
                             title=f"Importância das features — {sel}",
                             height=380, text_auto=".3f")
                fig.update_layout(yaxis=dict(autorange="reversed"),
                                   margin=dict(l=0,r=0,t=40,b=0),
                                   plot_bgcolor="rgba(0,0,0,0)",
                                   paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.dataframe(imp, use_container_width=True, hide_index=True)

            with st.expander("Como interpretar?"):
                st.markdown("""
- **Produtividade do ano anterior** — melhor preditor: safras têm alta continuidade temporal
- **Média móvel 3 anos** — suaviza variações pontuais e captura tendência de médio prazo
- **Tendência tecnológica** — reflete a evolução de sementes, defensivos e manejo ao longo dos anos
- **Clima** — temperatura e precipitação impactam diretamente o rendimento da cultura
- **Área relativa** — proxy da evolução da fronteira agrícola no estado
                """)
        except Exception as e:
            st.error(f"Erro: {e}")


# ============================================================
# TAB 4 — DATASET
# ============================================================
with tab_dados:
    st.subheader("Dataset histórico — CONAB 2000–2023")
    st.caption("Fonte: CONAB Séries Históricas de Grãos + Normais Climatológicas INMET 1991–2020")

    try:
        df = _dataset()
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Registros",       f"{len(df):,}")
        m2.metric("Estados",          df["estado"].nunique())
        m3.metric("Período",          f"{df['ano'].min()}–{df['ano'].max()}")
        m4.metric("Produt. média",    f"{df['produt_sc_ha'].mean():.1f} sc/ha")

        st.divider()

        col_f1, col_f2 = st.columns(2)
        sel_estados = col_f1.multiselect("Filtrar estados", sorted(df["estado"].unique()),
                                          default=sorted(df["estado"].unique()))
        sel_anos    = col_f2.slider("Período", int(df["ano"].min()), int(df["ano"].max()),
                                     (int(df["ano"].min()), int(df["ano"].max())))
        df_fil = df[df["estado"].isin(sel_estados) &
                    df["ano"].between(sel_anos[0], sel_anos[1])].reset_index(drop=True)

        try:
            import plotly.express as px
            fig = px.line(df_fil.sort_values("ano"), x="ano", y="produt_sc_ha",
                          color="estado", markers=True, height=360,
                          title="Evolução da produtividade por estado (sc/ha)",
                          labels={"produt_sc_ha":"sc/ha","ano":"Ano","estado":"Estado"})
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass

        cols_exibir = ["estado","regiao","ano","produt_sc_ha","area_mil_ha",
                       "temperatura_media_c","chuva_anual_mm","variacao_pct"]
        cols_exibir = [c for c in cols_exibir if c in df_fil.columns]
        st.dataframe(df_fil[cols_exibir], use_container_width=True, height=280)

        st.download_button("⬇️ Baixar CSV", df.to_csv(index=False).encode("utf-8"),
                            file_name="safrasmart_dataset.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Erro: {e}")


# ============================================================
# TAB 5 — SOBRE
# ============================================================
with tab_sobre:
    st.markdown("""
## 🌱 SafraSmart

Sistema de previsão de produtividade de soja com Machine Learning,
treinado em dados históricos reais do Brasil (CONAB 2000–2023).

### Fontes de dados
| Fonte | Dados | Acesso |
|-------|-------|--------|
| **CONAB** | Produtividade por estado (sc/ha), 2000–2023 | Gratuito |
| **INMET** | Normais climatológicas por estado, 1991–2020 | Gratuito |
| **NASA POWER** | Clima real por coordenada GPS (via `coletar_dados.py`) | Gratuito |
| **IBGE SIDRA** | Produção por município (via `coletar_dados.py`) | Gratuito |

### Modelos de ML
| Modelo | Tipo |
|--------|------|
| LinearRegression | Regressão linear (baseline) |
| Ridge | Regularização L2 |
| RandomForest | Ensemble de 300 árvores |
| GradientBoosting | Boosting sequencial |
| XGBoost | Extreme Gradient Boosting *(se instalado)* |

### Features do modelo
| Feature | Descrição |
|---------|-----------|
| `produt_lag1` / `produt_lag2` | Produtividade dos 2 anos anteriores |
| `media_movel_3a` | Média dos 3 anos anteriores (sem o ano atual) |
| `tendencia` | Evolução tecnológica: ano − 2000 |
| `area_relativa` | Área plantada / máxima histórica do estado |
| `temperatura_media_c` | Temperatura média anual (°C) |
| `chuva_anual_mm` | Precipitação total anual (mm) |
| `umidade_media_pct` | Umidade relativa média (%) |
| `regiao` | Região do Brasil |

### Para enriquecer com dados reais via API (requer internet)
```bash
python data/coletar_dados.py
```

---
*Dados: CONAB / IBGE / INMET. Projeto educacional — não substitui consultoria agronômica profissional.*
    """)
