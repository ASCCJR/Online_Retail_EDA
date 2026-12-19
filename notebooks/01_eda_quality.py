# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 01. Qualidade de Dados (Bronze → Silver) e Análise Exploratória — Online Retail
#
# Notebook fino seguindo o [**DS-AI Workflow**](https://github.com/ASCCJR/ds-ai-workflow):
# - Lê as camadas **`data/silver/`** e **`data/gold/`** (Parquet) geradas por `src/online_retail/etl.py`.
# - Todas as figuras usam `src/online_retail/viz.py` para gerar **visualizações auditáveis em texto** (**gráfico + resumo calculado + tabela** na mesma célula).
# - Audite via: `uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks/01_eda_quality.ipynb`

# %%
import json

import pandas as pd

from online_retail import ASSETS_DIR, DATA_DIR, EXPERIMENTS_DIR
from online_retail.etl import run_full_medallion
from online_retail.viz import (
    plot_country_performance,
    plot_heatmap_and_hourly_aov,
)

silver_path = DATA_DIR / "silver" / "transactions_clean.parquet"
summary_path = EXPERIMENTS_DIR / "kpi_summary.json"
if not silver_path.is_file() or not summary_path.is_file():
    run_full_medallion(download_if_missing=True)

silver_df = pd.read_parquet(silver_path)
country_df = pd.read_parquet(DATA_DIR / "gold" / "country_kpis.parquet")
summary = json.loads(summary_path.read_text(encoding="utf-8"))

audit = summary["silver_audit"]
audit_tbl = pd.DataFrame([{"etapa": k, "linhas": v} for k, v in audit.items()])
print("Auditoria quantitativa Bronze -> Silver:")
print(audit_tbl.to_string(index=False))

# %% [markdown]
# ## 1. Distribuição completa de Quantidade e Preço Unitário (vendas válidas, sem recorte oculto)
#
# Mostramos os quantis reais completos (incluindo `p99` e `max`) para enxergar a cauda longa sem ocultar outliers.

# %%
sales = silver_df[~silver_df["is_cancellation"]]
stats_tbl = pd.DataFrame(
    {
        "metrica": ["count", "min", "p25", "mediana", "p75", "p95", "p99", "max"],
        "quantity": [
            len(sales),
            sales["quantity"].min(),
            sales["quantity"].quantile(0.25),
            sales["quantity"].median(),
            sales["quantity"].quantile(0.75),
            sales["quantity"].quantile(0.95),
            sales["quantity"].quantile(0.99),
            sales["quantity"].max(),
        ],
        "unit_price_gbp": [
            len(sales),
            round(float(sales["unit_price"].min()), 3),
            round(float(sales["unit_price"].quantile(0.25)), 2),
            round(float(sales["unit_price"].median()), 2),
            round(float(sales["unit_price"].quantile(0.75)), 2),
            round(float(sales["unit_price"].quantile(0.95)), 2),
            round(float(sales["unit_price"].quantile(0.99)), 2),
            round(float(sales["unit_price"].max()), 2),
        ],
        "line_revenue_gbp": [
            len(sales),
            round(float(sales["revenue"].min()), 2),
            round(float(sales["revenue"].quantile(0.25)), 2),
            round(float(sales["revenue"].median()), 2),
            round(float(sales["revenue"].quantile(0.75)), 2),
            round(float(sales["revenue"].quantile(0.95)), 2),
            round(float(sales["revenue"].quantile(0.99)), 2),
            round(float(sales["revenue"].max()), 2),
        ],
    }
)
print(
    f"Vendas válidas na Silver: n={len(sales):,} linhas | "
    f"Sem CustomerID preservadas: {(~sales['has_customer_id']).sum():,} "
    f"({(~sales['has_customer_id']).mean() * 100:.1f}% das linhas, "
    f"£{sales.loc[~sales['has_customer_id'], 'revenue'].sum():,.2f} em vendas brutas)."
)
print(stats_tbl.to_string(index=False))

# %% [markdown]
# ## 2. Mercados Internacionais e Taxa de Cancelamento por País (Perguntas 2 e 5)

# %%
_ = plot_country_performance(
    country_df,
    top_n=10,
    save_path=ASSETS_DIR / "paises_e_cancelamentos.png",
)

# %% [markdown]
# ## 3. Padrão Temporal (Dia da Semana × Hora) e Ticket Médio (AOV) por Hora (Pergunta 3)
#
# Os eixos do gráfico de AOV por hora foram corrigidos (antes estavam hardcoded como *Mês* / *Receita Total*).

# %%
_ = plot_heatmap_and_hourly_aov(
    silver_df,
    save_path=ASSETS_DIR / "heatmap_dia_hora.png",
)
