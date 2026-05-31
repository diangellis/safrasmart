# 🌱 SafraSmart — Previsão de Produtividade de Soja com ML + IA

> Sistema de previsão de safra baseado em Machine Learning que combina variáveis
> agronômicas, climáticas e econômicas para estimar a produtividade final (sc/ha)
> e os resultados financeiros da safra de soja.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-189AB4)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📸 Funcionalidades

| Aba | Descrição |
|-----|-----------|
| 📊 Previsão | Previsão de produtividade, curva fenológica, análise de risco e financeira |
| 🏆 Comparar Modelos | Métricas R², RMSE, MAE e MAPE de todos os modelos treinados |
| 🔍 Importância de Features | Ranking de variáveis mais influentes no modelo |
| 📁 Dataset | Visualização e download do dataset de treino |
| ℹ️ Sobre | Documentação do projeto |

---

## 🚀 Instalação e execução

### Pré-requisitos

- Python 3.10 ou superior
- pip

### Passo a passo

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/safrasmart.git
cd safrasmart

# 2. Crie um ambiente virtual (recomendado)
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows

# 3. Instale as dependências
pip install -r requirements.txt

# 4. (Opcional) Configure a chave da API Anthropic para análise por IA
export ANTHROPIC_API_KEY="sk-ant-..."   # Linux / macOS
set ANTHROPIC_API_KEY=sk-ant-...        # Windows CMD

# 5. Execute o app
streamlit run app.py
```

O app abrirá automaticamente em `http://localhost:8501`.  
Na primeira execução, o dataset sintético e os modelos serão gerados automaticamente (~30 s).

---

## 🏗️ Estrutura do projeto

```
safrasmart/
│
├── app.py                    # Aplicativo Streamlit principal
├── requirements.txt
├── README.md
│
├── data/
│   ├── gerar_dataset.py      # Geração de dataset sintético (5 000 amostras)
│   └── safra_soja.csv        # Gerado automaticamente
│
├── models/
│   ├── treinar.py            # Treinamento, avaliação e predição
│   ├── *.pkl                 # Modelos serializados (gerados ao rodar)
│   └── metadata.json         # Métricas e melhor modelo
│
└── utils/
    ├── calculos.py           # Financeiro, riscos, curva fenológica, sensibilidade
    └── ia_analise.py         # Integração Claude API (análise narrativa)
```

---

## 🤖 Modelos de Machine Learning

| Modelo | Tipo | Notas |
|--------|------|-------|
| `LinearRegression` | Regressão linear | Baseline |
| `Ridge` | Regularização L2 | Robusto a multicolinearidade |
| `RandomForest` | Ensemble de árvores | Bom equilíbrio bias-variância |
| `GradientBoosting` | Boosting (sklearn) | Alta acurácia |
| `XGBoost` | Extreme Gradient Boosting | Geralmente o melhor |

O pipeline de pré-processamento aplica `StandardScaler` nas variáveis numéricas
e `OneHotEncoder` nas categóricas antes de treinar qualquer modelo.

---

## 📐 Variáveis de entrada

| Variável | Tipo | Descrição |
|----------|------|-----------|
| `area_ha` | Numérico | Área plantada em hectares |
| `safra_anterior` | Numérico | Produtividade da safra anterior (sc/ha) |
| `variedade` | Categórico | convencional / rr / intacta / vmax |
| `epoca` | Categórico | cedo / ideal / tardio |
| `chuva_mm` | Numérico | Precipitação acumulada no ciclo (mm) |
| `temperatura_c` | Numérico | Temperatura média (°C) |
| `deficit_hidrico` | Numérico | Déficit no florescimento (%) |
| `geadas` | Inteiro | Número de geadas ocorridas |
| `fertilidade` | Ordinal 1–5 | Nível de fertilidade do solo |
| `calagem` | Ordinal 0–2 | Grau de correção do solo |
| `pragas` | Ordinal 1–3 | Nível de manejo fitossanitário |
| `preco_saca` | Numérico | Preço esperado da saca (R$) |
| `custo_ha` | Numérico | Custo de produção por hectare (R$) |

---

## 💡 Análise com IA (Claude)

Quando a variável de ambiente `ANTHROPIC_API_KEY` está configurada,
o sistema consulta o modelo **Claude (Anthropic)** para gerar uma análise
agronômica em linguagem natural com:

- Avaliação geral do cenário
- Fatores positivos identificados
- Riscos e pontos de atenção
- Recomendação prática

---

## 📊 Dataset sintético

O dataset é gerado por `data/gerar_dataset.py` com relações agronômicas
baseadas em:

- **Embrapa Soja** — Tecnologias de Produção de Soja
- **CONAB** — Séries históricas de produtividade
- **MAPA / ZARC** — Zoneamento Agrícola de Risco Climático

Para uso em produção, substitua o CSV pelo seu histórico real de safras.

---

## 🔧 Uso programático

```python
from data.gerar_dataset import gerar_dataset
from models.treinar import treinar_todos, prever
from utils.calculos import calcular_financeiro, calcular_riscos

# Gerar dataset e treinar
df = gerar_dataset(5_000)
df.to_csv("data/safra_soja.csv", index=False)
resultados = treinar_todos()
print(resultados)

# Fazer uma previsão
entrada = {
    "safra_anterior": 58.0,
    "variedade": "intacta",
    "epoca": "ideal",
    "chuva_mm": 820,
    "temperatura_c": 26.0,
    "deficit_hidrico": 8.0,
    "geadas": 0,
    "fertilidade": 4,
    "calagem": 2,
    "pragas": 3,
}

resultado = prever(entrada, modelo_nome="XGBoost")
print(resultado)
# {'produtividade_sc_ha': 64.3, 'intervalo_inferior': 61.1,
#  'intervalo_superior': 67.5, 'modelo_usado': 'XGBoost'}

fin = calcular_financeiro(resultado["produtividade_sc_ha"],
                          area_ha=500, preco_saca=145, custo_ha=4200)
print(fin)
```

---

## 📝 Licença

MIT — veja [LICENSE](LICENSE) para detalhes.

---

## ⚠️ Aviso

> Este projeto tem finalidade **educacional e demonstrativa**.
> Os dados são sintéticos. Não substitui consultoria agronômica profissional.
