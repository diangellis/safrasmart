"""
data/coletar_dados.py
=====================
Coleta dados reais de duas fontes públicas e gratuitas:

  1. IBGE SIDRA  — produtividade de soja por município (Tabela 1612)
  2. NASA POWER  — temperatura e precipitação por coordenada GPS

Uso:
    python data/coletar_dados.py

Saída:
    data/dataset_completo.csv   (substitui o dataset CONAB embutido)
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import pandas as pd
import requests

DATA_DIR = Path(__file__).parent

MUNICIPIOS = [
    (5103403,"Sorriso",         -12.55,-55.72,"MT","Centro-Oeste"),
    (5107925,"Nova Mutum",      -13.83,-56.08,"MT","Centro-Oeste"),
    (5002704,"Dourados",        -22.22,-54.81,"MS","Centro-Oeste"),
    (4118204,"Ponta Grossa",    -25.09,-50.16,"PR","Sul"),
    (4104808,"Cascavel",        -24.96,-53.46,"PR","Sul"),
    (4303004,"Passo Fundo",     -28.26,-52.41,"RS","Sul"),
    (1702109,"Pedro Afonso",     -8.97,-48.17,"TO","Norte"),
    (2910727,"Correntina",      -13.35,-44.65,"BA","Nordeste"),
    (5209150,"Rio Verde",       -17.79,-50.93,"GO","Centro-Oeste"),
]
ANOS = list(range(2005, 2024))


def coletar_ibge() -> pd.DataFrame:
    print("Coletando IBGE SIDRA…")
    codigos = ",".join(str(m[0]) for m in MUNICIPIOS)
    anos    = ",".join(str(a) for a in ANOS)
    url = (f"https://apisidra.ibge.gov.br/values/t/1612/n6/{codigos}"
           f"/v/214/p/{anos}/c782/40124?formato=us&decimais=2&cabecalho=n")
    try:
        r = requests.get(url, timeout=60); r.raise_for_status()
        info = {str(m[0]):{"nome":m[1],"estado":m[4],"regiao":m[5]} for m in MUNICIPIOS}
        rows = []
        for d in r.json()[1:]:
            cod = str(d.get("D1C","")).strip()
            ano = str(d.get("D3C","")).strip()
            val = d.get("V","").strip()
            if val in ("","-","...","X") or not ano.isdigit(): continue
            try: kg = float(val.replace(",","."))
            except: continue
            m = info.get(cod, {})
            rows.append({"codigo_ibge":cod,"municipio":m.get("nome",cod),
                          "estado":m.get("estado",""),"regiao":m.get("regiao",""),
                          "ano":int(ano),"produt_sc_ha":round(kg/60,2)})
        df = pd.DataFrame(rows)
        print(f"  ✓ {len(df)} registros IBGE")
        return df
    except Exception as e:
        print(f"  ✗ Erro IBGE: {e}"); return pd.DataFrame()


def coletar_nasa() -> pd.DataFrame:
    print("Coletando NASA POWER…")
    rows = []
    for cod,nome,lat,lon,uf,reg in MUNICIPIOS:
        try:
            r = requests.get("https://power.larc.nasa.gov/api/temporal/annual/point",
                params={"parameters":"T2M,PRECTOTCORR,RH2M","community":"AG",
                        "longitude":lon,"latitude":lat,
                        "start":min(ANOS),"end":max(ANOS),"format":"JSON"}, timeout=30)
            r.raise_for_status()
            d = r.json()["properties"]["parameter"]
            for ano in ANOS:
                s = str(ano)
                t,p,h = d["T2M"].get(s), d["PRECTOTCORR"].get(s), d["RH2M"].get(s)
                if t and p:
                    rows.append({"codigo_ibge":cod,"ano":ano,
                                  "temperatura_media_c":round(float(t),2),
                                  "chuva_anual_mm":round(float(p),1),
                                  "umidade_media_pct":round(float(h),1) if h else None})
            print(f"  ✓ {nome}/{uf}")
        except Exception as e:
            print(f"  ✗ {nome}: {e}")
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    print(f"  ✓ {len(df)} registros NASA")
    return df


def processar(ibge, nasa) -> pd.DataFrame:
    df = pd.merge(ibge, nasa, on=["codigo_ibge","ano"], how="inner")
    df = df.sort_values(["estado","municipio","ano"])
    df["produt_lag1"]    = df.groupby("municipio")["produt_sc_ha"].shift(1)
    df["produt_lag2"]    = df.groupby("municipio")["produt_sc_ha"].shift(2)
    df["media_movel_3a"] = df.groupby("municipio")["produt_sc_ha"].transform(
                               lambda x: x.rolling(3, min_periods=2).mean()).round(2)
    df["tendencia"]      = df["ano"] - 2000
    max_a = df.groupby("estado")["produt_sc_ha"].transform("count")
    df["area_relativa"]  = (max_a / max_a.max()).round(3)
    df["variacao_pct"]   = df.groupby("municipio")["produt_sc_ha"].pct_change().mul(100).round(2)
    return df.dropna(subset=["produt_lag1","produt_lag2"]).reset_index(drop=True)


if __name__ == "__main__":
    ibge = coletar_ibge()
    nasa = coletar_nasa()
    if ibge.empty or nasa.empty:
        print("Falha na coleta. Verifique sua conexão."); sys.exit(1)
    df = processar(ibge, nasa)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ibge.to_csv(DATA_DIR/"ibge_soja_raw.csv", index=False)
    nasa.to_csv(DATA_DIR/"nasa_clima_raw.csv", index=False)
    df.to_csv(DATA_DIR/"dataset_completo.csv", index=False)
    print(f"\n✅ Concluído! {len(df)} registros salvos em dataset_completo.csv")
