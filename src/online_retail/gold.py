"""Camada Gold (Silver -> Gold): tabelas analíticas prontas para BI, EDA e decisão.

Gera 5 tabelas em `data/gold/*.parquet`:
1. `monthly_kpis.parquet`: receita bruta, cancelamentos, receita líquida, taxa de cancelamento e MoM.
2. `country_kpis.parquet`: receita líquida e taxa de cancelamento por país (responde Pergunta 5).
3. `rfm_customers.parquet`: RFM usando Monetary Líquido (neutralizando estornos no mesmo dia)
   com scores determinísticos (sem viés de ordenação de CustomerID) e cobertura de 100% dos clientes.
4. `cancellation_products.parquet`: ranking de cancelamentos por frequência vs. valor perdido
   + detecção de estornos totais no mesmo dia (explicando os -£245k!).
5. `market_basket_pairs.parquet`: top pares de produtos comprados juntos com suporte, confiança e lift
   (responde Pergunta 6).
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from online_retail import DATA_DIR


def build_monthly_kpis(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Agrega receita bruta, estornos, receita líquida e crescimento MoM por mês."""
    df = silver_df.copy()
    df["gross_sales"] = np.where(~df["is_cancellation"], df["revenue"], 0.0)
    df["cancellation_value"] = np.where(df["is_cancellation"], df["revenue"], 0.0)

    monthly = (
        df.groupby("year_month", as_index=False)
        .agg(
            gross_sales=("gross_sales", "sum"),
            cancellation_value=("cancellation_value", "sum"),
            net_revenue=("revenue", "sum"),
            total_invoices=("invoice_no", "nunique"),
            cancelled_invoices=("invoice_no", lambda s: s[df.loc[s.index, "is_cancellation"]].nunique()),
            unique_customers=("customer_id", "nunique"),
            rows=("invoice_no", "size"),
            min_date=("invoice_date", "min"),
            max_date=("invoice_date", "max"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )

    # Identifica meses completos (ex.: Dez/2011 só vai até dia 09!)
    monthly["days_covered"] = (monthly["max_date"] - monthly["min_date"]).dt.days + 1
    monthly["is_complete_month"] = monthly["days_covered"] >= 20

    monthly["cancel_rate_revenue_pct"] = (
        monthly["cancellation_value"].abs() / monthly["gross_sales"].replace(0, np.nan) * 100.0
    ).round(2)
    monthly["cancel_rate_invoices_pct"] = (
        monthly["cancelled_invoices"] / monthly["total_invoices"].replace(0, np.nan) * 100.0
    ).round(2)

    # MoM calculado apenas sobre meses completos consecutivos
    complete_mask = monthly["is_complete_month"]
    monthly["mom_net_growth_pct"] = np.nan
    monthly.loc[complete_mask, "mom_net_growth_pct"] = (
        monthly.loc[complete_mask, "net_revenue"].pct_change() * 100.0
    ).round(2)

    for col in ("gross_sales", "cancellation_value", "net_revenue"):
        monthly[col] = monthly[col].round(2)

    return monthly.drop(columns=["min_date", "max_date"])


def build_country_kpis(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Agrega receita líquida e taxa de cancelamento por país (responde Pergunta 5)."""
    df = silver_df.copy()
    df["gross_sales"] = np.where(~df["is_cancellation"], df["revenue"], 0.0)
    df["cancellation_value"] = np.where(df["is_cancellation"], df["revenue"], 0.0)

    by_country = (
        df.groupby("country", as_index=False)
        .agg(
            gross_sales=("gross_sales", "sum"),
            cancellation_value=("cancellation_value", "sum"),
            net_revenue=("revenue", "sum"),
            total_invoices=("invoice_no", "nunique"),
            cancelled_invoices=("invoice_no", lambda s: s[df.loc[s.index, "is_cancellation"]].nunique()),
            unique_customers=("customer_id", "nunique"),
        )
        .sort_values("net_revenue", ascending=False)
        .reset_index(drop=True)
    )

    total_net = float(by_country["net_revenue"].sum()) or 1.0
    by_country["revenue_share_pct"] = (by_country["net_revenue"] / total_net * 100.0).round(2)
    by_country["cancel_rate_revenue_pct"] = (
        by_country["cancellation_value"].abs() / by_country["gross_sales"].replace(0, np.nan) * 100.0
    ).fillna(0.0).round(2)
    by_country["cancel_rate_invoices_pct"] = (
        by_country["cancelled_invoices"] / by_country["total_invoices"].replace(0, np.nan) * 100.0
    ).fillna(0.0).round(2)

    for col in ("gross_sales", "cancellation_value", "net_revenue"):
        by_country[col] = by_country[col].round(2)

    return by_country


def detect_same_day_reversals(silver_df: pd.DataFrame, *, min_value: float = 10000.0) -> pd.DataFrame:
    """Identifica compras de alto valor totalmente estornadas pelo mesmo cliente no mesmo dia."""
    with_cust = silver_df[silver_df["has_customer_id"]].copy()
    with_cust["tx_date"] = with_cust["invoice_date"].dt.date

    sales = with_cust[(~with_cust["is_cancellation"]) & (with_cust["revenue"] >= min_value)][
        ["customer_id", "stock_code", "description", "tx_date", "invoice_no", "invoice_date", "quantity", "revenue"]
    ]
    cancels = with_cust[(with_cust["is_cancellation"]) & (with_cust["revenue"].abs() >= min_value)][
        ["customer_id", "stock_code", "tx_date", "invoice_no", "invoice_date", "quantity", "revenue"]
    ]

    merged = sales.merge(
        cancels,
        on=["customer_id", "stock_code", "tx_date"],
        suffixes=("_sale", "_cancel"),
    )
    exact = merged[merged["quantity_sale"] == -merged["quantity_cancel"]].copy()
    if exact.empty:
        return exact

    exact["minutes_to_cancel"] = (
        (exact["invoice_date_cancel"] - exact["invoice_date_sale"]).dt.total_seconds() / 60.0
    ).round(1)
    return exact.sort_values("revenue_sale", ascending=False).reset_index(drop=True)


def _assign_rfm_segment(row: pd.Series) -> str:
    """Classificação determinística e mutuamente exclusiva cobrindo 100% da base."""
    r, f, m = int(row["r_score"]), int(row["f_score"]), int(row["m_score"])
    if r >= 3 and f >= 3 and m >= 3:
        return "Campeões"
    if r >= 3 and f == 1 and m <= 2:
        return "Novos Clientes"
    if r >= 3:
        return "Leais e Promissores"
    if r <= 2 and (f >= 3 or m >= 3):
        return "Em Risco (Alto Valor)"
    return "Hibernando"


def build_rfm_customers(silver_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Calcula RFM com Monetary Líquido (vendas + estornos) e scores determinísticos."""
    identified = silver_df[silver_df["has_customer_id"]].copy()
    sales_only = identified[~identified["is_cancellation"]].copy()
    snapshot_date = identified["invoice_date"].max() + pd.Timedelta(days=1)

    # Recência e Frequência sobre vendas reais; Monetário LÍQUIDO sobre vendas + estornos
    sales_agg = sales_only.groupby("customer_id", as_index=False).agg(
        last_purchase=("invoice_date", "max"),
        frequency=("invoice_no", "nunique"),
        gross_sales=("revenue", "sum"),
    )
    net_agg = identified.groupby("customer_id", as_index=False).agg(
        monetary_net=("revenue", "sum"),
        cancelled_invoices=("invoice_no", lambda s: s[identified.loc[s.index, "is_cancellation"]].nunique()),
    )

    rfm = sales_agg.merge(net_agg, on="customer_id", how="left")
    rfm["recency_days"] = (snapshot_date - rfm["last_purchase"]).dt.days.astype("int32")
    rfm["cancellation_value"] = (rfm["monetary_net"] - rfm["gross_sales"]).round(2)

    # Remove clientes com Monetary Líquido <= 0 (ex.: compras 100% estornadas como IDs 12346 e 16446!)
    reversed_customers = rfm[rfm["monetary_net"] <= 0]
    rfm_active = rfm[rfm["monetary_net"] > 0].copy().reset_index(drop=True)

    # Scores determinísticos (rank method='average' evita desempate arbitrário por CustomerID!)
    rfm_active["r_score"] = pd.qcut(
        rfm_active["recency_days"].rank(method="average"), q=4, labels=[4, 3, 2, 1]
    ).astype("int32")

    # Frequência em faixas explícitas de negócio: 1 | 2 | 3-5 | 6+ pedidos
    rfm_active["f_score"] = pd.cut(
        rfm_active["frequency"],
        bins=[0, 1, 2, 5, np.inf],
        labels=[1, 2, 3, 4],
    ).astype("int32")

    rfm_active["m_score"] = pd.qcut(
        rfm_active["monetary_net"].rank(method="average"), q=4, labels=[1, 2, 3, 4]
    ).astype("int32")

    rfm_active["rfm_code"] = (
        rfm_active["r_score"].astype(str)
        + rfm_active["f_score"].astype(str)
        + rfm_active["m_score"].astype(str)
    )
    rfm_active["segment"] = rfm_active.apply(_assign_rfm_segment, axis=1)

    for col in ("gross_sales", "monetary_net", "cancellation_value"):
        rfm_active[col] = rfm_active[col].round(2)

    rfm_audit = {
        "customers_with_sales": len(rfm),
        "fully_reversed_customers_excluded": len(reversed_customers),
        "fully_reversed_gross_sales_gbp": round(float(reversed_customers["gross_sales"].sum()), 2),
        "rfm_active_customers": len(rfm_active),
    }
    return rfm_active.drop(columns=["last_purchase"]), rfm_audit


def build_cancellation_products(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Consolida cancelamentos por produto (frequência crônica vs. impacto financeiro)."""
    cancels = silver_df[silver_df["is_cancellation"]].copy()
    prod = (
        cancels.groupby(["stock_code", "description"], as_index=False)
        .agg(
            cancel_lines=("invoice_no", "size"),
            cancelled_invoices=("invoice_no", "nunique"),
            units_cancelled=("quantity", lambda s: int(s.abs().sum())),
            lost_revenue=("revenue", "sum"),
        )
        .sort_values("lost_revenue", ascending=True)
        .reset_index(drop=True)
    )
    prod["lost_revenue"] = prod["lost_revenue"].round(2)
    return prod


def build_market_basket_pairs(
    silver_df: pd.DataFrame,
    *,
    min_pair_invoices: int = 100,
    max_items_per_invoice: int = 50,
    top_n: int = 20,
) -> pd.DataFrame:
    """Calcula co-ocorrência de produtos comprados juntos (suporte, confiança e lift)."""
    sales = silver_df[~silver_df["is_cancellation"]][["invoice_no", "description"]].drop_duplicates()

    # Filtra faturas com 2 a `max_items_per_invoice` itens distintos (evita explosão combinatória de pedidos gigantes)
    inv_sizes = sales.groupby("invoice_no").size()
    valid_invoices = inv_sizes[(inv_sizes >= 2) & (inv_sizes <= max_items_per_invoice)].index
    filtered = sales[sales["invoice_no"].isin(valid_invoices)]

    n_invoices = int(filtered["invoice_no"].nunique())
    if n_invoices == 0:
        return pd.DataFrame(
            columns=["product_a", "product_b", "pair_invoices", "support_pct", "confidence_a_to_b_pct", "lift"]
        )

    item_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()

    for _, group in filtered.groupby("invoice_no")["description"]:
        items = sorted(set(group.tolist()))
        item_counts.update(items)
        pair_counts.update(combinations(items, 2))

    rows = []
    for (prod_a, prod_b), pair_n in pair_counts.items():
        if pair_n < min_pair_invoices:
            continue
        support = pair_n / n_invoices
        prob_a = item_counts[prod_a] / n_invoices
        prob_b = item_counts[prod_b] / n_invoices
        conf_a_to_b = pair_n / item_counts[prod_a]
        lift = support / (prob_a * prob_b)
        rows.append(
            {
                "product_a": prod_a,
                "product_b": prod_b,
                "pair_invoices": pair_n,
                "support_pct": round(support * 100.0, 2),
                "confidence_a_to_b_pct": round(conf_a_to_b * 100.0, 2),
                "lift": round(lift, 2),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["product_a", "product_b", "pair_invoices", "support_pct", "confidence_a_to_b_pct", "lift"]
        )

    return (
        pd.DataFrame(rows)
        .sort_values(["pair_invoices", "lift"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def run_silver_to_gold(
    silver_path: Path | None = None,
    *,
    gold_dir: Path | None = None,
) -> dict:
    """Materializa todas as tabelas analíticas Gold em Parquet e retorna resumo de KPIs."""
    src = silver_path or (DATA_DIR / "silver" / "transactions_clean.parquet")
    out_dir = gold_dir or (DATA_DIR / "gold")
    out_dir.mkdir(parents=True, exist_ok=True)

    silver_df = pd.read_parquet(src)

    monthly_df = build_monthly_kpis(silver_df)
    country_df = build_country_kpis(silver_df)
    rfm_df, rfm_audit = build_rfm_customers(silver_df)
    cancels_df = build_cancellation_products(silver_df)
    reversals_df = detect_same_day_reversals(silver_df, min_value=10000.0)
    basket_df = build_market_basket_pairs(silver_df, min_pair_invoices=100, top_n=20)

    monthly_df.to_parquet(out_dir / "monthly_kpis.parquet", index=False)
    country_df.to_parquet(out_dir / "country_kpis.parquet", index=False)
    rfm_df.to_parquet(out_dir / "rfm_customers.parquet", index=False)
    cancels_df.to_parquet(out_dir / "cancellation_products.parquet", index=False)
    reversals_df.to_parquet(out_dir / "same_day_reversals.parquet", index=False)
    basket_df.to_parquet(out_dir / "market_basket_pairs.parquet", index=False)

    total_gross = round(float(monthly_df["gross_sales"].sum()), 2)
    total_cancel = round(float(monthly_df["cancellation_value"].sum()), 2)
    total_net = round(float(monthly_df["net_revenue"].sum()), 2)
    cancel_rate_rev = round(abs(total_cancel) / total_gross * 100.0, 2) if total_gross else 0.0

    # Estatísticas de segmentos RFM
    seg_summary = (
        rfm_df.groupby("segment", as_index=False)
        .agg(customers=("customer_id", "count"), net_revenue=("monetary_net", "sum"))
        .sort_values("net_revenue", ascending=False)
    )
    seg_summary["customers_pct"] = (seg_summary["customers"] / len(rfm_df) * 100.0).round(2)
    seg_summary["revenue_pct"] = (seg_summary["net_revenue"] / seg_summary["net_revenue"].sum() * 100.0).round(2)
    seg_summary["net_revenue"] = seg_summary["net_revenue"].round(2)

    complete_2011 = monthly_df[monthly_df["year_month"].str.startswith("2011-") & monthly_df["is_complete_month"]]
    best_mom_row = complete_2011.loc[complete_2011["mom_net_growth_pct"].idxmax()]
    worst_rev_row = complete_2011.loc[complete_2011["net_revenue"].idxmin()]
    peak_rev_row = complete_2011.loc[complete_2011["net_revenue"].idxmax()]

    summary = {
        "financial_totals_gbp": {
            "gross_sales": total_gross,
            "cancellations": total_cancel,
            "net_revenue": total_net,
            "cancellation_rate_revenue_pct": cancel_rate_rev,
        },
        "seasonality_2011_complete_months": {
            "peak_month": str(peak_rev_row["year_month"]),
            "peak_net_revenue_gbp": float(peak_rev_row["net_revenue"]),
            "lowest_month": str(worst_rev_row["year_month"]),
            "lowest_net_revenue_gbp": float(worst_rev_row["net_revenue"]),
            "highest_mom_month": str(best_mom_row["year_month"]),
            "highest_mom_growth_pct": float(best_mom_row["mom_net_growth_pct"]),
        },
        "rfm_audit": rfm_audit,
        "rfm_segments": seg_summary.to_dict(orient="records"),
        "same_day_reversals_over_10k_count": len(reversals_df),
        "same_day_reversals_over_10k_gbp": round(float(reversals_df["revenue_sale"].sum()), 2)
        if not reversals_df.empty
        else 0.0,
        "top_market_basket_pair": basket_df.iloc[0].to_dict() if not basket_df.empty else None,
    }

    print(
        f"Silver -> Gold concluído | Bruta: £{total_gross:,.2f} | "
        f"Estornos: £{total_cancel:,.2f} ({cancel_rate_rev:.2f}%) | "
        f"Líquida: £{total_net:,.2f} | "
        f"RFM ativos: {rfm_audit['rfm_active_customers']:,} "
        f"(excluídos 100% estornados: {rfm_audit['fully_reversed_customers_excluded']})"
    )
    return summary
