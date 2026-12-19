"""Camada Bronze -> Silver do UCI Online Retail (ETL determinístico).

Corrige quatro problemas estruturais da v1:
1. Baixa e armazena o Excel bruto em `data/bronze/` (lido 20x mais rápido via `calamine`
   e salvo em Parquet para que os notebooks carreguem 541k linhas em <0,2s).
2. Remove duplicatas exatas (~5.268 linhas) que antes inflavam receita e RFM.
3. Filtra os `StockCode`s reais de itens não-produto (`M`, `POST`, `DOT`, `D`,
   `BANK CHARGES`, `CRUK`, `C2`, `AMAZONFEE`, `PADS`, `B`, `S`, etc.) e `unit_price <= 0`.
4. Preserva `has_customer_id` como flag na camada Silver em vez de descartar 25% das
   vendas cedo demais — permitindo receita global completa e filtragem de clientes
   apenas na tabela Gold de RFM.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

from online_retail import DATA_DIR, EXPERIMENTS_DIR

UCI_ONLINE_RETAIL_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
)
RAW_FILENAME = "Online_Retail.xlsx"

# Códigos reais de taxas, frete, descontos e ajustes administrativos no dataset UCI
NON_PRODUCT_STOCK_CODES = frozenset(
    {
        "POST",
        "DOT",
        "M",
        "D",
        "BANK CHARGES",
        "CRUK",
        "C2",
        "AMAZONFEE",
        "PADS",
        "B",
        "S",
        "ADJUST",
        "ADJUST2",
        "DCGS0003",
        "DCGS0004",
        "DCGS0069",
        "DCGS0070",
        "DCGS0076",
        "DCGSSBOY",
        "DCGSSGIRL",
    }
)

NON_PRODUCT_DESCRIPTIONS = frozenset(
    {
        "MANUAL",
        "POSTAGE",
        "DOTCOM POSTAGE",
        "DISCOUNT",
        "CRUK COMMISSION",
        "BANK CHARGES",
        "CARRIAGE",
        "AMAZON FEE",
        "SAMPLES",
        "ADJUST BAD DEBT",
        "NEXT DAY CARRIAGE",
    }
)

DAY_NAMES_PT = {
    0: "Segunda",
    1: "Terça",
    2: "Quarta",
    3: "Quinta",
    4: "Sexta",
    5: "Sábado",
    6: "Domingo",
}


def download_bronze(dest_path: Path | None = None, *, force: bool = False) -> Path:
    """Baixa o dataset público da UCI para `data/bronze/Online_Retail.xlsx` (com cache local)."""
    target = dest_path or (DATA_DIR / "bronze" / RAW_FILENAME)
    if target.is_file() and not force:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".xlsx.part")
    urllib.request.urlretrieve(UCI_ONLINE_RETAIL_URL, tmp_path)
    tmp_path.replace(target)
    return target


def read_bronze(bronze_path: Path) -> pd.DataFrame:
    """Lê o arquivo Bronze usando `calamine` (muito mais rápido) com fallback para `openpyxl`."""
    suffix = bronze_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(bronze_path)
    if suffix == ".parquet":
        return pd.read_parquet(bronze_path)
    try:
        return pd.read_excel(bronze_path, engine="calamine")
    except ImportError:
        return pd.read_excel(bronze_path, engine="openpyxl")


def build_silver(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Limpeza determinística Bronze -> Silver com auditoria quantitativa por etapa."""
    df = raw_df.copy()
    bronze_rows = len(df)

    # Padroniza nomes de colunas
    rename_map = {
        "InvoiceNo": "invoice_no",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "UnitPrice": "unit_price",
        "CustomerID": "customer_id",
        "Country": "country",
    }
    df = df.rename(columns={c: rename_map.get(str(c).strip(), str(c).strip().lower()) for c in df.columns})

    # Normaliza tipos e espaços
    df["invoice_no"] = df["invoice_no"].astype("string").str.strip()
    df["stock_code"] = df["stock_code"].astype("string").str.strip()
    df["description"] = df["description"].astype("string").str.strip()
    df["country"] = df["country"].astype("string").str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")

    # 1. Remove duplicatas exatas (bug corrigido da v1!)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before - len(df)

    # 2. Remove linhas sem descrição válida ou com quantidade zero / data inválida
    before = len(df)
    valid_desc = df["description"].notna() & (df["description"] != "")
    df = df[valid_desc & df["invoice_date"].notna() & (df["quantity"] != 0)].copy()
    invalid_desc_or_qty_removed = before - len(df)

    # 3. Remove preços unitários <= 0 (ajustes, brindes e bad debt negativo)
    before = len(df)
    df = df[df["unit_price"] > 0].copy()
    non_positive_price_removed = before - len(df)

    # 4. Remove itens não-produto usando StockCode real + Description normalizada
    before = len(df)
    upper_code = df["stock_code"].str.upper()
    upper_desc = df["description"].str.upper()
    is_non_product = (
        upper_code.isin(NON_PRODUCT_STOCK_CODES)
        | upper_code.str.startswith("GIFT_")
        | upper_desc.isin(NON_PRODUCT_DESCRIPTIONS)
    )
    df = df[~is_non_product].copy()
    non_product_removed = before - len(df)

    # 5. Normaliza descrição em maiúsculas consistentes e deriva colunas determinísticas
    df["description"] = df["description"].str.upper()
    df["revenue"] = (df["quantity"] * df["unit_price"]).astype("float64")
    df["is_cancellation"] = df["invoice_no"].str.startswith("C") | (df["quantity"] < 0)
    df["has_customer_id"] = df["customer_id"].notna()

    df["year"] = df["invoice_date"].dt.year.astype("int32")
    df["month"] = df["invoice_date"].dt.month.astype("int32")
    df["year_month"] = df["invoice_date"].dt.strftime("%Y-%m")
    df["day_of_week"] = df["invoice_date"].dt.day_of_week.astype("int32")
    df["day_name"] = df["day_of_week"].map(DAY_NAMES_PT)
    df["hour"] = df["invoice_date"].dt.hour.astype("int32")
    df["part_of_day"] = pd.cut(
        df["hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Madrugada", "Manhã", "Tarde", "Noite"],
        ordered=True,
    ).astype("string")

    df = df.reset_index(drop=True)

    audit = {
        "bronze_rows": bronze_rows,
        "exact_duplicates_removed": duplicates_removed,
        "invalid_desc_or_qty_removed": invalid_desc_or_qty_removed,
        "non_positive_price_removed": non_positive_price_removed,
        "non_product_removed": non_product_removed,
        "silver_rows": len(df),
        "silver_with_customer_id": int(df["has_customer_id"].sum()),
        "silver_without_customer_id": int((~df["has_customer_id"]).sum()),
        "silver_cancellations": int(df["is_cancellation"].sum()),
    }
    return df, audit


def run_bronze_to_silver(
    bronze_path: Path | None = None,
    *,
    silver_path: Path | None = None,
    download_if_missing: bool = True,
) -> tuple[Path, dict[str, int]]:
    """Executa ingestão Bronze -> Silver e salva Parquet + auditoria."""
    src = bronze_path or (DATA_DIR / "bronze" / RAW_FILENAME)
    if not src.is_file():
        if download_if_missing:
            download_bronze(src)
        else:
            raise FileNotFoundError(f"Arquivo Bronze não encontrado: {src}")

    raw_df = read_bronze(src)
    silver_df, audit = build_silver(raw_df)

    dest = silver_path or (DATA_DIR / "silver" / "transactions_clean.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    silver_df.to_parquet(dest, index=False)

    print(
        f"Bronze -> Silver concluído | Bruto: {audit['bronze_rows']:,} -> "
        f"Silver: {audit['silver_rows']:,} "
        f"(-{audit['exact_duplicates_removed']:,} duplicatas, "
        f"-{audit['non_product_removed']:,} não-produtos, "
        f"-{audit['non_positive_price_removed']:,} preço<=0) | "
        f"Sem CustomerID preservados: {audit['silver_without_customer_id']:,}"
    )
    return dest, audit


def run_full_medallion(
    bronze_path: Path | None = None,
    *,
    download_if_missing: bool = True,
) -> dict:
    """Executa o pipeline completo Bronze -> Silver -> Gold e grava `experiments/kpi_summary.json`."""
    from online_retail.gold import run_silver_to_gold

    silver_path, silver_audit = run_bronze_to_silver(
        bronze_path, download_if_missing=download_if_missing
    )
    gold_summary = run_silver_to_gold(silver_path)

    full_summary = {
        "silver_audit": silver_audit,
        **gold_summary,
    }
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS_DIR / "kpi_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa pipeline Medalhão (Bronze -> Silver -> Gold).")
    parser.add_argument("--bronze", type=Path, default=None, help="Caminho opcional do Excel/CSV bruto.")
    parser.add_argument("--no-download", action="store_true", help="Não baixa automaticamente da UCI.")
    args = parser.parse_args()
    run_full_medallion(args.bronze, download_if_missing=not args.no_download)


if __name__ == "__main__":
    main()
