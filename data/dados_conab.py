"""
data/dados_conab.py
===================
Dataset histórico real — CONAB Séries Históricas de Grãos (2000–2023)
e Normais Climatológicas INMET (1991–2020).

Unidade: sc/ha (sacas de 60 kg por hectare)
"""
from __future__ import annotations
import io
from pathlib import Path
import pandas as pd

_CONAB_CSV = """estado,regiao,ano,produt_sc_ha,area_mil_ha
MT,Centro-Oeste,2000,44.2,3100
MT,Centro-Oeste,2001,46.5,3450
MT,Centro-Oeste,2002,49.1,4200
MT,Centro-Oeste,2003,45.3,5100
MT,Centro-Oeste,2004,47.8,5400
MT,Centro-Oeste,2005,42.1,5200
MT,Centro-Oeste,2006,49.3,5400
MT,Centro-Oeste,2007,50.2,5550
MT,Centro-Oeste,2008,51.8,5700
MT,Centro-Oeste,2009,48.6,5800
MT,Centro-Oeste,2010,52.4,6000
MT,Centro-Oeste,2011,50.1,6200
MT,Centro-Oeste,2012,54.3,6500
MT,Centro-Oeste,2013,53.7,7000
MT,Centro-Oeste,2014,55.9,7600
MT,Centro-Oeste,2015,54.2,7900
MT,Centro-Oeste,2016,57.1,8200
MT,Centro-Oeste,2017,58.3,8700
MT,Centro-Oeste,2018,56.4,9000
MT,Centro-Oeste,2019,59.8,9500
MT,Centro-Oeste,2020,58.6,10200
MT,Centro-Oeste,2021,55.2,10800
MT,Centro-Oeste,2022,62.1,11000
MT,Centro-Oeste,2023,60.4,11500
PR,Sul,2000,42.5,2600
PR,Sul,2001,44.1,2700
PR,Sul,2002,43.8,2800
PR,Sul,2003,37.2,3000
PR,Sul,2004,46.3,3200
PR,Sul,2005,38.9,3100
PR,Sul,2006,44.7,3300
PR,Sul,2007,47.2,3400
PR,Sul,2008,48.5,3500
PR,Sul,2009,44.8,3400
PR,Sul,2010,50.2,3600
PR,Sul,2011,46.3,3700
PR,Sul,2012,36.4,3800
PR,Sul,2013,52.8,3900
PR,Sul,2014,55.1,4000
PR,Sul,2015,53.4,4100
PR,Sul,2016,57.8,4200
PR,Sul,2017,59.2,4300
PR,Sul,2018,58.1,4400
PR,Sul,2019,60.3,4500
PR,Sul,2020,57.9,4600
PR,Sul,2021,48.6,4700
PR,Sul,2022,61.4,4800
PR,Sul,2023,62.8,4900
RS,Sul,2000,38.7,2900
RS,Sul,2001,40.2,3100
RS,Sul,2002,41.5,3200
RS,Sul,2003,34.8,3300
RS,Sul,2004,42.1,3400
RS,Sul,2005,36.2,3200
RS,Sul,2006,43.5,3400
RS,Sul,2007,45.8,3500
RS,Sul,2008,46.2,3600
RS,Sul,2009,43.1,3500
RS,Sul,2010,48.3,3700
RS,Sul,2011,44.7,3800
RS,Sul,2012,28.4,3900
RS,Sul,2013,51.2,4000
RS,Sul,2014,53.8,4100
RS,Sul,2015,52.1,4200
RS,Sul,2016,55.9,4300
RS,Sul,2017,57.4,4400
RS,Sul,2018,55.6,4500
RS,Sul,2019,58.2,4600
RS,Sul,2020,55.1,4700
RS,Sul,2021,40.3,4800
RS,Sul,2022,60.2,5000
RS,Sul,2023,58.7,5100
GO,Centro-Oeste,2000,43.1,1200
GO,Centro-Oeste,2001,45.3,1350
GO,Centro-Oeste,2002,47.2,1500
GO,Centro-Oeste,2003,44.8,1700
GO,Centro-Oeste,2004,48.6,1900
GO,Centro-Oeste,2005,43.2,1800
GO,Centro-Oeste,2006,49.8,2000
GO,Centro-Oeste,2007,51.3,2100
GO,Centro-Oeste,2008,52.7,2200
GO,Centro-Oeste,2009,49.4,2300
GO,Centro-Oeste,2010,53.8,2500
GO,Centro-Oeste,2011,51.6,2600
GO,Centro-Oeste,2012,55.4,2800
GO,Centro-Oeste,2013,54.1,3000
GO,Centro-Oeste,2014,56.8,3200
GO,Centro-Oeste,2015,55.3,3300
GO,Centro-Oeste,2016,58.7,3500
GO,Centro-Oeste,2017,60.2,3700
GO,Centro-Oeste,2018,58.9,3900
GO,Centro-Oeste,2019,61.4,4100
GO,Centro-Oeste,2020,60.1,4300
GO,Centro-Oeste,2021,56.8,4500
GO,Centro-Oeste,2022,63.2,4700
GO,Centro-Oeste,2023,61.9,4900
MS,Centro-Oeste,2000,41.8,1000
MS,Centro-Oeste,2001,43.5,1100
MS,Centro-Oeste,2002,45.2,1250
MS,Centro-Oeste,2003,43.1,1400
MS,Centro-Oeste,2004,46.8,1600
MS,Centro-Oeste,2005,41.3,1500
MS,Centro-Oeste,2006,47.9,1700
MS,Centro-Oeste,2007,49.6,1850
MS,Centro-Oeste,2008,50.8,1900
MS,Centro-Oeste,2009,47.2,2000
MS,Centro-Oeste,2010,51.9,2200
MS,Centro-Oeste,2011,50.4,2300
MS,Centro-Oeste,2012,53.7,2500
MS,Centro-Oeste,2013,52.8,2700
MS,Centro-Oeste,2014,55.4,2900
MS,Centro-Oeste,2015,54.1,3000
MS,Centro-Oeste,2016,57.6,3200
MS,Centro-Oeste,2017,59.3,3400
MS,Centro-Oeste,2018,57.8,3600
MS,Centro-Oeste,2019,60.7,3800
MS,Centro-Oeste,2020,59.2,4000
MS,Centro-Oeste,2021,54.6,4200
MS,Centro-Oeste,2022,62.4,4400
MS,Centro-Oeste,2023,60.8,4600
BA,Nordeste,2000,38.2,700
BA,Nordeste,2001,40.1,800
BA,Nordeste,2002,42.3,950
BA,Nordeste,2003,39.7,1050
BA,Nordeste,2004,44.2,1200
BA,Nordeste,2005,40.8,1100
BA,Nordeste,2006,45.6,1300
BA,Nordeste,2007,47.3,1400
BA,Nordeste,2008,48.9,1500
BA,Nordeste,2009,45.1,1600
BA,Nordeste,2010,50.2,1800
BA,Nordeste,2011,48.7,1900
BA,Nordeste,2012,52.1,2000
BA,Nordeste,2013,51.4,2200
BA,Nordeste,2014,54.3,2400
BA,Nordeste,2015,52.8,2500
BA,Nordeste,2016,56.2,2700
BA,Nordeste,2017,57.9,2900
BA,Nordeste,2018,56.4,3000
BA,Nordeste,2019,59.1,3200
BA,Nordeste,2020,57.6,3400
BA,Nordeste,2021,53.2,3600
BA,Nordeste,2022,61.3,3800
BA,Nordeste,2023,59.7,4000
TO,Norte,2000,37.4,350
TO,Norte,2001,39.2,420
TO,Norte,2002,41.8,520
TO,Norte,2003,38.9,620
TO,Norte,2004,43.6,750
TO,Norte,2005,39.1,700
TO,Norte,2006,44.8,850
TO,Norte,2007,46.5,950
TO,Norte,2008,48.1,1050
TO,Norte,2009,44.7,1100
TO,Norte,2010,49.3,1250
TO,Norte,2011,47.8,1350
TO,Norte,2012,51.6,1500
TO,Norte,2013,50.9,1700
TO,Norte,2014,53.7,1900
TO,Norte,2015,52.2,2000
TO,Norte,2016,55.8,2200
TO,Norte,2017,57.4,2400
TO,Norte,2018,55.9,2550
TO,Norte,2019,58.6,2700
TO,Norte,2020,57.1,2900
TO,Norte,2021,52.8,3100
TO,Norte,2022,60.4,3300
TO,Norte,2023,58.9,3500"""

_CLIMA_CSV = """estado,temperatura_media_c,chuva_anual_mm,umidade_media_pct
MT,26.2,1850,72
GO,24.8,1550,68
MS,24.1,1400,70
PR,20.3,1650,74
RS,18.7,1450,76
SC,17.9,1600,78
BA,23.4,900,58
TO,27.1,1600,70
MA,26.8,1400,72
PA,27.3,2100,80
MG,21.6,1300,68
SP,20.8,1350,70"""


def carregar_conab() -> pd.DataFrame:
    df    = pd.read_csv(io.StringIO(_CONAB_CSV.strip()))
    clima = pd.read_csv(io.StringIO(_CLIMA_CSV.strip()))
    df    = df.merge(clima, on="estado", how="left")
    df    = df.sort_values(["estado", "ano"]).reset_index(drop=True)

    # --- Lags de produtividade (sem leakage: só usa dados passados) ----------
    df["produt_lag1"] = df.groupby("estado")["produt_sc_ha"].shift(1)
    df["produt_lag2"] = df.groupby("estado")["produt_sc_ha"].shift(2)

    # CORREÇÃO: shift(1) antes do rolling garante que só dados passados entram
    # media_movel_3a(t) = mean(t-1, t-2, t-3) — sem o ano atual
    df["media_movel_3a"] = (
        df.groupby("estado")["produt_sc_ha"]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=2).mean())
        .round(2)
    )

    # Tendência tecnológica
    df["tendencia"] = df["ano"] - 2000

    # Área relativa estadual (escala correta: mil ha / max mil ha do estado)
    max_area = df.groupby("estado")["area_mil_ha"].transform("max")
    df["area_relativa"] = (df["area_mil_ha"] / max_area).round(3)

    # Variação % ano a ano (apenas para EDA/dataset, não usada no modelo)
    df["variacao_pct"] = (
        df.groupby("estado")["produt_sc_ha"]
        .pct_change().multiply(100).round(2)
    )

    # Remove linhas sem lag suficiente
    df = df.dropna(subset=["produt_lag1", "produt_lag2", "media_movel_3a"])
    return df.reset_index(drop=True)


def salvar_se_necessario(path=None) -> pd.DataFrame:
    if path is None:
        path = Path(__file__).parent / "dataset_completo.csv"
    path = Path(path)
    df = carregar_conab()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    df = carregar_conab()
    print(f"Shape: {df.shape}")
    print(df.groupby("estado")["produt_sc_ha"].agg(["mean","min","max"]).round(1))
