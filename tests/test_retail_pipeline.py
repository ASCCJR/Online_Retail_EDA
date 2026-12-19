"""Testes de integridade da arquitetura Medalhão (Bronze -> Silver -> Gold)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from online_retail.etl import build_silver
from online_retail.gold import (
    build_cancellation_products,
    build_country_kpis,
    build_market_basket_pairs,
    build_monthly_kpis,
    build_rfm_customers,
    detect_same_day_reversals,
)


def _sample_bronze_df() -> pd.DataFrame:
    rows = [
        # Venda normal cliente 1001 + duplicata exata
        ("500001", "85123A", "HEART HOLDER", 10, "2011-01-10 10:00:00", 2.50, 1001.0, "United Kingdom"),
        ("500001", "85123A", "HEART HOLDER", 10, "2011-01-10 10:00:00", 2.50, 1001.0, "United Kingdom"),
        ("500001", "22423", "CAKESTAND", 2, "2011-01-10 10:00:00", 12.00, 1001.0, "United Kingdom"),
        # Itens não-produto que a v1 deixava passar por StockCode real
        ("500001", "POST", "POSTAGE", 1, "2011-01-10 10:00:00", 18.00, 1001.0, "United Kingdom"),
        ("500002", "M", "Manual", 1, "2011-01-11 11:00:00", 50.00, 1001.0, "United Kingdom"),
        ("500002", "BANK CHARGES", "Bank Charges", 1, "2011-01-11 11:00:00", 15.00, 1001.0, "United Kingdom"),
        # Preço zero (deve ser removido)
        ("500003", "85123A", "HEART HOLDER", 5, "2011-01-12 09:00:00", 0.00, 1002.0, "United Kingdom"),
        # Venda sem CustomerID (deve ficar na Silver para receita global!)
        ("500004", "85123A", "HEART HOLDER", 4, "2011-01-15 14:00:00", 2.50, np.nan, "Germany"),
        # Compra + estorno total 12 minutos depois (cliente 16446)
        ("500010", "23843", "PAPER CRAFT", 10000, "2011-02-05 09:00:00", 2.00, 16446.0, "United Kingdom"),
        ("C500011", "23843", "PAPER CRAFT", -10000, "2011-02-05 09:12:00", 2.00, 16446.0, "United Kingdom"),
        # Mais 4 clientes para permitir quartis RFM determinísticos e market basket
        ("500020", "85123A", "HEART HOLDER", 20, "2011-02-10 10:00:00", 2.50, 1002.0, "Germany"),
        ("500020", "22423", "CAKESTAND", 3, "2011-02-10 10:00:00", 12.00, 1002.0, "Germany"),
        ("500021", "85123A", "HEART HOLDER", 5, "2011-03-01 10:00:00", 2.50, 1002.0, "Germany"),
        ("500022", "22423", "CAKESTAND", 5, "2011-03-10 15:00:00", 12.00, 1003.0, "France"),
        ("C500023", "22423", "CAKESTAND", -1, "2011-03-11 15:00:00", 12.00, 1003.0, "France"),
        ("500024", "85123A", "HEART HOLDER", 8, "2011-03-20 12:00:00", 2.50, 1004.0, "Spain"),
        ("500025", "85123A", "HEART HOLDER", 15, "2011-03-25 11:00:00", 2.50, 1005.0, "United Kingdom"),
        ("500025", "22423", "CAKESTAND", 2, "2011-03-25 11:00:00", 12.00, 1005.0, "United Kingdom"),
    ]
    return pd.DataFrame(
        rows,
        columns=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"],
    )


def test_silver_removes_duplicates_non_products_and_zero_price_while_keeping_guest_sales() -> None:
    silver, audit = build_silver(_sample_bronze_df())
    assert audit["exact_duplicates_removed"] == 1
    assert audit["non_product_removed"] == 3
    assert audit["non_positive_price_removed"] == 1
    assert (silver["unit_price"] > 0).all()
    assert not silver["stock_code"].isin(["POST", "M", "BANK CHARGES"]).any()
    # Venda sem CustomerID preservada na Silver para receita global
    assert audit["silver_without_customer_id"] == 1


def test_monthly_and_country_accounting_identities() -> None:
    silver, _ = build_silver(_sample_bronze_df())
    monthly = build_monthly_kpis(silver)
    country = build_country_kpis(silver)

    assert np.allclose(monthly["gross_sales"] + monthly["cancellation_value"], monthly["net_revenue"])
    assert np.allclose(country["gross_sales"] + country["cancellation_value"], country["net_revenue"])
    assert np.isclose(monthly["net_revenue"].sum(), country["net_revenue"].sum())


def test_same_day_reversal_detected_and_excluded_from_active_rfm() -> None:
    silver, _ = build_silver(_sample_bronze_df())
    reversals = detect_same_day_reversals(silver, min_value=10000.0)
    assert len(reversals) == 1
    assert int(reversals.loc[0, "customer_id"]) == 16446
    assert np.isclose(reversals.loc[0, "minutes_to_cancel"], 12.0)

    rfm, rfm_audit = build_rfm_customers(silver)
    assert rfm_audit["fully_reversed_customers_excluded"] == 1
    assert 16446 not in set(rfm["customer_id"])
    assert (rfm["monetary_net"] > 0).all()
    # 100% dos clientes cobertos por segmentos definidos (sem balde 'Outros')
    assert "Outros" not in set(rfm["segment"])
    assert rfm["segment"].notna().all()


def test_cancellations_and_market_basket_pairs() -> None:
    silver, _ = build_silver(_sample_bronze_df())
    cancels = build_cancellation_products(silver)
    assert "PAPER CRAFT" in set(cancels["description"])
    assert cancels.iloc[0]["lost_revenue"] == -20000.0

    basket = build_market_basket_pairs(silver, min_pair_invoices=2, top_n=5)
    assert len(basket) == 1
    assert int(basket.loc[0, "pair_invoices"]) == 3
    assert basket.loc[0, "lift"] > 0
