"""Helpers de visualizações auditáveis em texto: gráfico + resumo + tabela.

Todas as funções derivam o gráfico, o resumo calculado em tempo de execução e
a tabela da MESMA agregação, corrigindo os problemas da v1 (eixos hardcoded,
estatísticas truncadas no p99 e células visuais sem representação textual).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PALETTE = {
    "primary": "#1D4ED8",
    "secondary": "#0EA5E9",
    "accent": "#EA580C",
    "danger": "#DC2626",
    "success": "#059669",
    "muted": "#64748B",
}


def _emit_summary_and_table(summary_md: str, table: pd.DataFrame) -> None:
    try:
        from IPython.display import Markdown, display

        if "ipykernel" in sys.modules:
            display(Markdown(summary_md))
            display(table)
            return
    except ImportError:
        pass
    print(summary_md)
    print(table.to_string(index=False))


def _save_if_requested(fig: plt.Figure, save_path: Path | None) -> None:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_monthly_revenue_and_mom(
    monthly_df: pd.DataFrame, *, save_path: Path | None = None
) -> pd.DataFrame:
    """Plota Receita Bruta vs. Líquida mensal (2011 completo) + MoM líquido."""
    complete_2011 = monthly_df[
        monthly_df["year_month"].str.startswith("2011-") & monthly_df["is_complete_month"]
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    x = np.arange(len(complete_2011))
    axes[0].plot(
        x,
        complete_2011["gross_sales"] / 1000.0,
        marker="o",
        linestyle="--",
        color=PALETTE["secondary"],
        linewidth=1.8,
        label="Receita Bruta (£ mil)",
    )
    axes[0].plot(
        x,
        complete_2011["net_revenue"] / 1000.0,
        marker="o",
        color=PALETTE["primary"],
        linewidth=2.4,
        label="Receita Líquida (£ mil)",
    )
    axes[0].set_xticks(x, labels=complete_2011["year_month"], rotation=45, ha="right")
    axes[0].set_ylabel("Receita (£ mil)")
    axes[0].set_xlabel("Mês (2011 — meses completos)")
    axes[0].set_title("Receita Bruta vs. Líquida Mensal (Jan–Nov/2011)")
    axes[0].legend()
    axes[0].grid(alpha=0.3, linestyle="--")

    mom_vals = complete_2011["mom_net_growth_pct"].fillna(0.0)
    bar_colors = [PALETTE["success"] if v >= 0 else PALETTE["danger"] for v in mom_vals]
    bars = axes[1].bar(x, mom_vals, color=bar_colors, width=0.6)
    axes[1].axhline(0, color="#1E293B", linewidth=0.9)
    axes[1].set_xticks(x, labels=complete_2011["year_month"], rotation=45, ha="right")
    axes[1].set_ylabel("Crescimento MoM Líquido (%)")
    axes[1].set_xlabel("Mês")
    axes[1].set_title("Variação MoM da Receita Líquida (%)")
    axes[1].set_ylim(min(mom_vals.min(), -10) * 1.25, max(mom_vals.max(), 10) * 1.22)
    axes[1].grid(axis="y", alpha=0.3, linestyle="--")
    for bar, raw_val in zip(bars, complete_2011["mom_net_growth_pct"]):
        if pd.isna(raw_val):
            continue
        va = "bottom" if raw_val >= 0 else "top"
        y_pos = raw_val + 1.5 if raw_val >= 0 else raw_val - 1.5
        axes[1].text(bar.get_x() + bar.get_width() / 2, y_pos, f"{raw_val:+.1f}%", ha="center", va=va, fontsize=8)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    peak = complete_2011.loc[complete_2011["net_revenue"].idxmax()]
    low = complete_2011.loc[complete_2011["net_revenue"].idxmin()]
    best_mom = complete_2011.loc[complete_2011["mom_net_growth_pct"].idxmax()]
    table = complete_2011[
        ["year_month", "gross_sales", "cancellation_value", "net_revenue", "cancel_rate_revenue_pct", "mom_net_growth_pct"]
    ].reset_index(drop=True)
    summary = (
        f"**Resumo calculado (Sazonalidade 2011 — 11 meses completos, Dez/2011 parcial omitido):** "
        f"Pico líquido em **{peak['year_month']}** (**£{peak['net_revenue']:,.2f}**), menor mês em "
        f"**{low['year_month']}** (**£{low['net_revenue']:,.2f}**) e maior salto MoM em "
        f"**{best_mom['year_month']}** (**{best_mom['mom_net_growth_pct']:+.2f}%**). "
        f"Diferença total Bruta vs. Líquida em Jan–Nov/2011: **£{(complete_2011['gross_sales'] - complete_2011['net_revenue']).sum():,.2f}** em estornos."
    )
    _emit_summary_and_table(summary, table)
    return table


def plot_country_performance(
    country_df: pd.DataFrame, *, top_n: int = 10, save_path: Path | None = None
) -> pd.DataFrame:
    """Plota Top N países fora do UK por receita líquida + taxa de cancelamento por país."""
    intl = country_df[country_df["country"] != "United Kingdom"].head(top_n).copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    bars1 = axes[0].barh(intl["country"], intl["net_revenue"] / 1000.0, color=PALETTE["primary"])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, float(intl["net_revenue"].max() / 1000.0) * 1.24)
    axes[0].set_xlabel("Receita Líquida (£ mil)")
    axes[0].set_title(f"Top {len(intl)} Mercados Internacionais (Excl. UK)")
    for bar, val in zip(bars1, intl["net_revenue"] / 1000.0):
        axes[0].text(val + 3, bar.get_y() + bar.get_height() / 2, f"£{val:,.1f}k", va="center", fontsize=8.5)

    bars2 = axes[1].barh(intl["country"], intl["cancel_rate_revenue_pct"], color=PALETTE["accent"])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(float(intl["cancel_rate_revenue_pct"].max()), 5.0) * 1.25)
    axes[1].set_xlabel("Taxa de Cancelamento sobre Receita Bruta (%)")
    axes[1].set_title("Taxa de Cancelamento por País (Top 10 Excl. UK)")
    for bar, val in zip(bars2, intl["cancel_rate_revenue_pct"]):
        axes[1].text(val + 0.25, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    uk = country_df[country_df["country"] == "United Kingdom"].iloc[0]
    top_intl = intl.iloc[0]
    worst_cancel = intl.loc[intl["cancel_rate_revenue_pct"].idxmax()]
    table = intl[
        ["country", "net_revenue", "revenue_share_pct", "total_invoices", "cancel_rate_invoices_pct", "cancel_rate_revenue_pct"]
    ].reset_index(drop=True)
    summary = (
        f"**Resumo calculado (Mercados e Cancelamentos por País):** O **United Kingdom** concentra "
        f"**{uk['revenue_share_pct']:.1f}%** da receita líquida (**£{uk['net_revenue']:,.2f}**, "
        f"cancelamento de **{uk['cancel_rate_revenue_pct']:.2f}%**). Fora do UK, lidera **{top_intl['country']}** "
        f"(**£{top_intl['net_revenue']:,.2f}**); entre os Top 10 internacionais, a maior taxa de cancelamento "
        f"em receita ocorre em **{worst_cancel['country']}** (**{worst_cancel['cancel_rate_revenue_pct']:.2f}%**)."
    )
    _emit_summary_and_table(summary, table)
    return table


def plot_heatmap_and_hourly_aov(
    silver_df: pd.DataFrame, *, save_path: Path | None = None
) -> pd.DataFrame:
    """Plota Heatmap Dia x Hora (vendas) e Ticket Médio (AOV) por hora com eixos corretos."""
    sales = silver_df[~silver_df["is_cancellation"]].copy()
    day_order = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]

    pivot = sales.pivot_table(
        index="day_name", columns="hour", values="revenue", aggfunc="sum", fill_value=0.0
    ).reindex(day_order)

    # AOV por fatura (nível InvoiceNo!)
    invoices = (
        sales.groupby("invoice_no", as_index=False)
        .agg(invoice_value=("revenue", "sum"), hour=("hour", "first"), part_of_day=("part_of_day", "first"))
    )
    hourly = (
        invoices.groupby("hour", as_index=False)
        .agg(invoices=("invoice_no", "count"), gross_sales=("invoice_value", "sum"), aov_gbp=("invoice_value", "mean"))
        .sort_values("hour")
    )
    hourly["gross_sales"] = hourly["gross_sales"].round(2)
    hourly["aov_gbp"] = hourly["aov_gbp"].round(2)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

    sns.heatmap(pivot / 1000.0, cmap="YlOrRd", linewidths=0.4, cbar_kws={"label": "Receita Bruta (£ mil)"}, ax=axes[0])
    axes[0].set_title("Receita Bruta por Dia da Semana e Hora do Dia")
    axes[0].set_xlabel("Hora do Dia (0–23)")
    axes[0].set_ylabel("Dia da Semana")

    # Eixos CORRIGIDOS (na v1 apareciam hardcoded como 'Mês' e 'Receita Total'!)
    axes[1].plot(hourly["hour"], hourly["aov_gbp"], marker="o", color=PALETTE["primary"], linewidth=2.2)
    axes[1].set_title("Ticket Médio da Fatura (AOV) por Hora do Dia")
    axes[1].set_xlabel("Hora do Dia (0–23)")
    axes[1].set_ylabel("Ticket Médio por Fatura (£)")
    axes[1].grid(alpha=0.3, linestyle="--")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    part_tbl = (
        invoices.groupby("part_of_day", as_index=False)
        .agg(pedidos=("invoice_no", "count"), receita_bruta=("invoice_value", "sum"), aov_gbp=("invoice_value", "mean"))
        .sort_values("receita_bruta", ascending=False)
        .reset_index(drop=True)
    )
    part_tbl["receita_bruta"] = part_tbl["receita_bruta"].round(2)
    part_tbl["aov_gbp"] = part_tbl["aov_gbp"].round(2)

    peak_hour_rev = hourly.loc[hourly["gross_sales"].idxmax()]
    peak_hour_aov = hourly[hourly["invoices"] >= 50].loc[hourly[hourly["invoices"] >= 50]["aov_gbp"].idxmax()]
    sat_total = float(pivot.loc["Sábado"].sum())
    summary = (
        f"**Resumo calculado (Padrão Temporal e AOV por Hora):** Maior volume de receita ocorre às "
        f"**{int(peak_hour_rev['hour'])}h** (**£{peak_hour_rev['gross_sales']:,.2f}**, `{int(peak_hour_rev['invoices']):,}` faturas). "
        f"Entre horas relevantes (`>=50` pedidos), o maior ticket médio (AOV) ocorre às "
        f"**{int(peak_hour_aov['hour'])}h** (**£{peak_hour_aov['aov_gbp']:,.2f}**). "
        f"Sábado registra **£{sat_total:,.2f}** (operação sem faturamento aos sábados)."
    )
    _emit_summary_and_table(summary, part_tbl)
    return part_tbl


def plot_rfm_segments(rfm_df: pd.DataFrame, *, save_path: Path | None = None) -> pd.DataFrame:
    """Plota participação de Clientes (%) vs. Receita Líquida (%) por segmento RFM."""
    seg = (
        rfm_df.groupby("segment", as_index=False)
        .agg(
            clientes=("customer_id", "count"),
            receita_liquida=("monetary_net", "sum"),
            recencia_med=("recency_days", "median"),
            freq_med=("frequency", "median"),
            ticket_cliente_med=("monetary_net", "median"),
        )
        .sort_values("receita_liquida", ascending=False)
        .reset_index(drop=True)
    )
    seg["clientes_%"] = (seg["clientes"] / seg["clientes"].sum() * 100.0).round(2)
    seg["receita_%"] = (seg["receita_liquida"] / seg["receita_liquida"].sum() * 100.0).round(2)
    seg["receita_liquida"] = seg["receita_liquida"].round(2)
    seg["ticket_cliente_med"] = seg["ticket_cliente_med"].round(2)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    y = np.arange(len(seg))
    h = 0.36
    b1 = ax.barh(y - h / 2, seg["clientes_%"], height=h, color=PALETTE["secondary"], label="% da Base de Clientes")
    b2 = ax.barh(y + h / 2, seg["receita_%"], height=h, color=PALETTE["primary"], label="% da Receita Líquida")
    ax.set_yticks(y, labels=seg["segment"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(float(seg["receita_%"].max()), float(seg["clientes_%"].max())) * 1.22)
    ax.set_xlabel("Participação (%)")
    ax.set_title(f"Segmentação RFM (Monetary Líquido, n={len(rfm_df):,} clientes ativos)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    for bar in b1:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    champ = seg.loc[seg["segment"] == "Campeões"].iloc[0]
    risk = seg.loc[seg["segment"] == "Em Risco (Alto Valor)"].iloc[0]
    summary = (
        f"**Resumo calculado (RFM Líquido, 100% de cobertura sem balde 'Outros'):** "
        f"**Campeões** são **{champ['clientes_%']:.1f}%** dos clientes (`{int(champ['clientes']):,}`) e geram "
        f"**{champ['receita_%']:.1f}%** da receita líquida (**£{champ['receita_liquida']:,.2f}**). "
        f"**Em Risco (Alto Valor)** somam `{int(risk['clientes']):,}` clientes (**{risk['clientes_%']:.1f}%**) "
        f"com **£{risk['receita_liquida']:,.2f}** (**{risk['receita_%']:.1f}%**) em receita histórica a reativar."
    )
    _emit_summary_and_table(summary, seg)
    return seg


def plot_cancellations_dual(
    cancels_df: pd.DataFrame, *, top_n: int = 10, save_path: Path | None = None
) -> pd.DataFrame:
    """Plota lado a lado Top N cancelados por frequência crônica vs. valor financeiro."""
    top_freq = cancels_df.sort_values("cancel_lines", ascending=False).head(top_n).copy()
    top_val = cancels_df.sort_values("lost_revenue", ascending=True).head(top_n).copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    b1 = axes[0].barh(top_freq["description"].str.slice(0, 32), top_freq["cancel_lines"], color=PALETTE["accent"])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, float(top_freq["cancel_lines"].max()) * 1.20)
    axes[0].set_xlabel("Ocorrências de Cancelamento")
    axes[0].set_title(f"Top {top_n} Cancelamentos Crônicos (Frequência)")
    for bar, val in zip(b1, top_freq["cancel_lines"]):
        axes[0].text(val + 2, bar.get_y() + bar.get_height() / 2, f"{int(val)}", va="center", fontsize=8.5)

    loss_k = top_val["lost_revenue"].abs() / 1000.0
    b2 = axes[1].barh(top_val["description"].str.slice(0, 32), loss_k, color=PALETTE["danger"])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, float(loss_k.max()) * 1.24)
    axes[1].set_xlabel("Valor Cancelado (£ mil)")
    axes[1].set_title(f"Top {top_n} Maior Impacto Financeiro em Estornos")
    for bar, val in zip(b2, loss_k):
        axes[1].text(val + 2, bar.get_y() + bar.get_height() / 2, f"-£{val:,.1f}k", va="center", fontsize=8.5)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    top_c = top_freq.iloc[0]
    top2_loss = float(top_val.head(2)["lost_revenue"].abs().sum())
    total_loss = float(cancels_df["lost_revenue"].abs().sum()) or 1.0
    table = top_val[["stock_code", "description", "cancel_lines", "units_cancelled", "lost_revenue"]].reset_index(drop=True)
    summary = (
        f"**Resumo calculado (Cancelamentos Crônicos vs. Eventos Atípicos):** "
        f"Em frequência crônica lidera **`{top_c['description']}`** (`{int(top_c['cancel_lines'])}` linhas canceladas, "
        f"`£{top_c['lost_revenue']:,.2f}`). Em valor financeiro, apenas os **2 maiores produtos** somam "
        f"**£{top2_loss:,.2f}** (**{top2_loss / total_loss * 100:.1f}%** de todos os £{total_loss:,.2f} cancelados)."
    )
    _emit_summary_and_table(summary, table)
    return table


def plot_market_basket_top(
    basket_df: pd.DataFrame, *, top_n: int = 10, save_path: Path | None = None
) -> pd.DataFrame:
    """Plota Top N pares comprados juntos (responde Pergunta 6 — Market Basket)."""
    top = basket_df.head(top_n).copy()
    top["par"] = top["product_a"].str.slice(0, 22) + " + " + top["product_b"].str.slice(0, 22)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bars = ax.barh(top["par"], top["pair_invoices"], color=PALETTE["success"])
    ax.invert_yaxis()
    ax.set_xlim(0, float(top["pair_invoices"].max()) * 1.28)
    ax.set_xlabel("Faturas com o Par Comprado Junto")
    ax.set_title(f"Top {len(top)} Pares Comprados Juntos (Market Basket — Co-ocorrência e Lift)")
    for bar, row in zip(bars, top.itertuples()):
        ax.text(
            row.pair_invoices + 8,
            bar.get_y() + bar.get_height() / 2,
            f"{row.pair_invoices} (lift {row.lift:.1f}x)",
            va="center",
            fontsize=8.5,
        )
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    best = top.iloc[0]
    table = top[["product_a", "product_b", "pair_invoices", "support_pct", "confidence_a_to_b_pct", "lift"]].reset_index(drop=True)
    summary = (
        f"**Resumo calculado (Market Basket — Top {len(top)} pares):** O par mais frequente é "
        f"**`{best['product_a']}` + `{best['product_b']}`**, presente em **{int(best['pair_invoices'])} faturas** "
        f"(suporte **{best['support_pct']:.2f}%**, confiança **{best['confidence_a_to_b_pct']:.1f}%**, "
        f"**lift = {best['lift']:.1f}×** acima do acaso)."
    )
    _emit_summary_and_table(summary, table)
    return table
