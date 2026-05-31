# Previsão de Produtividade de Soja com Machine Learning

[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

## Sobre o Projeto

Este projeto aplica técnicas de Machine Learning para prever a produtividade de safras de soja no Brasil, usando dados históricos reais da CONAB (2000–2023) e normais climatológicas do INMET.

A ideia surgiu do interesse em entender como variáveis como clima, histórico de produtividade e tendência tecnológica se combinam para determinar o resultado de uma safra. O app permite que o usuário informe os dados da sua lavoura e receba uma estimativa de produtividade em sc/ha, junto com análise financeira e indicadores de risco.

## Fonte dos Dados

Os dados de produtividade utilizados vêm da **[CONAB — Séries Históricas de Grãos](https://www.conab.gov.br/info-agro/safras/serie-historica-das-safras)**, cobrindo 7 estados produtores (MT, PR, RS, GO, MS, BA, TO) de 2000 a 2023. Os dados climáticos são das **Normais Climatológicas do INMET (1991–2020)**.

Também é possível enriquecer o dataset com dados reais via **NASA POWER API** e **IBGE SIDRA** (ambas gratuitas), rodando o script `data/coletar_dados.py`.

## Tecnologias Utilizadas

As dependências estão listadas no `requirements.txt`. As principais são:

- **Python**
- **Streamlit**
- **scikit-learn**
- **XGBoost**
- **Pandas / NumPy**
- **Plotly**

## Modelos Treinados

O projeto treina e compara quatro modelos de regressão, todos avaliados com R², RMSE, MAE e MAPE:

- **LinearRegression** — baseline
- **Ridge** — regressão com regularização L2
- **RandomForest** — ensemble de 300 árvores
- **GradientBoosting** — boosting sequencial

O XGBoost também é suportado, caso esteja instalado.

## Resultados

O **GradientBoosting** foi o modelo com melhor desempenho, atingindo R² de 0.91 no conjunto de teste. A variável mais influente foi a tendência tecnológica (evolução de sementes e manejo ao longo dos anos), seguida da média móvel de produtividade dos 3 anos anteriores — o que faz sentido agronômico, dado que safras têm alta continuidade temporal.

O app exibe:
- Produtividade prevista em sc/ha com intervalo de confiança
- Histórico estadual com a previsão marcada no gráfico
- Curva de crescimento fenológico (estágios R1 a R8)
- Análise financeira: receita, custo, lucro e ponto de equilíbrio
- Indicadores de risco climático, fitossanitário, econômico e de solo
- Comparação de performance entre todos os modelos treinados

## Como Executar

1. Clone o repositório:
```
git clone https://github.com/diangellis/safrasmart.git
cd safrasmart
```

2. Crie e ative o ambiente virtual:
```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/macOS
```

3. Instale as dependências:
```
pip install -r requirements.txt
```

4. Rode o app:
```
streamlit run app.py
```

O app abre em `http://localhost:8501`. Na primeira execução, os modelos são treinados automaticamente (cerca de 30 segundos).

## Licença

Este projeto está licenciado sob a Licença MIT. Veja o arquivo `LICENSE` para mais detalhes.

## Autor

**Gabriel Di Angellis Basilio Ferreira**

- [LinkedIn](https://www.linkedin.com/in/gabriel-ferreira-011356385/)
- Email: `diangellis4@gmail.com`
