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
# # 02. Análise de Negócio: Sazonalidade, RFM Líquido, Cancelamentos e Market Basket
#
# Notebook fino conectado às tabelas **`data/gold/`** (Parquet) geradas por
# `src/online_retail/gold.py`. Todos os números e recomendações são derivados em
# tempo de execução a partir das mesmas agregações exibidas nos gráficos.

# %%
import json

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

from online_retail import ASSETS_DIR, DATA_DIR, EXPERIMENTS_DIR
from online_retail.etl import run_full_medallion
from online_retail.viz import (
    plot_cancellations_dual,
    plot_market_basket_top,
    plot_monthly_revenue_and_mom,
    plot_rfm_segments,
)

gold_dir = DATA_DIR / "gold"
summary_path = EXPERIMENTS_DIR / "kpi_summary.json"
if not (gold_dir / "monthly_kpis.parquet").is_file() or not summary_path.is_file():
    run_full_medallion(download_if_missing=True)

silver_df = pd.read_parquet(DATA_DIR / "silver" / "transactions_clean.parquet")
monthly_df = pd.read_parquet(gold_dir / "monthly_kpis.parquet")
rfm_df = pd.read_parquet(gold_dir / "rfm_customers.parquet")
cancels_df = pd.read_parquet(gold_dir / "cancellation_products.parquet")
reversals_df = pd.read_parquet(gold_dir / "same_day_reversals.parquet")
basket_df = pd.read_parquet(gold_dir / "market_basket_pairs.parquet")
summary = json.loads(summary_path.read_text(encoding="utf-8"))

fin = summary["financial_totals_gbp"]
print(
    f"Totais consolidados (Dez/2010–Dez/2011) | "
    f"Receita Bruta: £{fin['gross_sales']:,.2f} | "
    f"Cancelamentos: £{fin['cancellations']:,.2f} ({fin['cancellation_rate_revenue_pct']:.2f}%) | "
    f"Receita Líquida: £{fin['net_revenue']:,.2f}"
)

# %% [markdown]
# ## 1. Sazonalidade e Crescimento MoM Líquido (Pergunta 1)
#
# Comparamos **Receita Bruta** vs. **Receita Líquida** (descontando estornos) nos 11 meses completos de 2011 (Jan–Nov; Dez/2011 vai apenas até o dia 09).

# %%
_ = plot_monthly_revenue_and_mom(
    monthly_df,
    save_path=ASSETS_DIR / "receita_temporal.png",
)

# %% [markdown]
# ## 2. Decomposição Semanal e Detecção de Anomalias Diárias (Receita Líquida)

# %%
daily = (
    silver_df.set_index("invoice_date")["revenue"]
    .resample("D")
    .sum()
    .loc["2011-01-01":"2011-11-30"]
    .to_frame("net_revenue")
)
daily["ma_30"] = daily["net_revenue"].rolling(30).mean()
daily["std_30"] = daily["net_revenue"].rolling(30).std()
daily["upper_band"] = daily["ma_30"] + 3.0 * daily["std_30"]
daily["is_anomaly"] = daily["net_revenue"] > daily["upper_band"]

decomp = seasonal_decompose(daily["net_revenue"], model="additive", period=7)

fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.2), sharex=True)
axes[0].plot(daily.index, daily["net_revenue"] / 1000.0, alpha=0.45, color="#0EA5E9", label="Receita Líquida Diária")
axes[0].plot(daily.index, daily["ma_30"] / 1000.0, color="#1D4ED8", linewidth=2, label="Média Móvel 30d")
axes[0].plot(daily.index, daily["upper_band"] / 1000.0, color="#DC2626", linestyle="--", label="Limite +3σ")
anoms = daily[daily["is_anomaly"]]
axes[0].scatter(anoms.index, anoms["net_revenue"] / 1000.0, color="#DC2626", s=65, zorder=5, label=f"Anomalias ({len(anoms)})")
axes[0].set_ylabel("Receita Líquida (£ mil)")
axes[0].set_title("Receita Líquida Diária, Tendência 30d e Anomalias (+3σ) — Jan–Nov/2011")
axes[0].legend(loc="upper left")
axes[0].grid(alpha=0.3, linestyle="--")

axes[1].plot(decomp.trend.index, decomp.trend / 1000.0, color="#059669", linewidth=2, label="Tendência (Decomposição Aditiva, p=7)")
axes[1].set_ylabel("Tendência (£ mil)")
axes[1].set_xlabel("Data (2011)")
axes[1].legend(loc="upper left")
axes[1].grid(alpha=0.3, linestyle="--")
fig.tight_layout()
plt.show()

print(
    f"Resumo calculado (Série Diária Líquida 2011, n={len(daily)} dias): "
    f"Média diária = £{daily['net_revenue'].mean():,.2f} | "
    f"Mediana = £{daily['net_revenue'].median():,.2f} | "
    f"Anomalias (> MA30 + 3σ): {len(anoms)} dia(s)."
)
if not anoms.empty:
    print(anoms[["net_revenue", "ma_30", "upper_band"]].round(2).to_string())

# %% [markdown]
# ## 3. Auditoria de Estornos Pareados no Mesmo Dia e Impacto no RFM
#
# Antes de segmentar clientes, isolamos compras de alto valor (`>= £10k`) que foram **100% canceladas pelo mesmo cliente minutos depois** — evitando que entrem como receita real ou clientes VIP artificiais.

# %%
rfm_audit = summary["rfm_audit"]
print(
    f"Auditoria de estornos no mesmo dia (>= £10k): {len(reversals_df)} eventos "
    f"somando £{summary['same_day_reversals_over_10k_gbp']:,.2f} em compras totalmente revertidas."
)
if not reversals_df.empty:
    cols = [
        "customer_id",
        "description",
        "invoice_no_sale",
        "invoice_no_cancel",
        "quantity_sale",
        "revenue_sale",
        "minutes_to_cancel",
    ]
    print(reversals_df[cols].to_string(index=False))

print(
    f"\nImpacto no RFM: {rfm_audit['fully_reversed_customers_excluded']} clientes com Monetary Líquido <= £0 "
    f"(£{rfm_audit['fully_reversed_gross_sales_gbp']:,.2f} de vendas brutas 100% estornadas) foram excluídos da base ativa "
    f"({rfm_audit['rfm_active_customers']:,} clientes ativos finais)."
)

# %% [markdown]
# ## 4. Segmentação RFM (Monetary Líquido e Scores Determinísticos)

# %%
_ = plot_rfm_segments(
    rfm_df,
    save_path=ASSETS_DIR / "segmentacao_rfm.png",
)

# %% [markdown]
# ## 5. Cancelamentos: Produtos Crônicos vs. Eventos Extremos (Pergunta 4)

# %%
_ = plot_cancellations_dual(
    cancels_df,
    top_n=10,
    save_path=ASSETS_DIR / "top_produtos_cancelados.png",
)

# %% [markdown]
# ## 6. Market Basket — Produtos Frequentemente Comprados Juntos (Pergunta 6)

# %%
_ = plot_market_basket_top(
    basket_df,
    top_n=10,
    save_path=ASSETS_DIR / "market_basket.png",
)
