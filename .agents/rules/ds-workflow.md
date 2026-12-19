# Regras do Projeto de Dados (Online Retail EDA — DS-AI Workflow)

1. **Arquitetura Medalhão real:**
   - `data/bronze/` guarda o arquivo original `Online_Retail.xlsx` imutável.
   - `data/silver/transactions_clean.parquet` aplica limpeza determinística (deduplicação exata, remoção de `StockCode`s não-produto, `unit_price > 0`), preservando `has_customer_id` e `is_cancellation` para não perder 25% das vendas globais.
   - `data/gold/` materializa as tabelas analíticas prontas em Parquet (`monthly_kpis`, `country_kpis`, `rfm_customers`, `cancellation_products`, `market_basket_pairs`).

2. **Integridade financeira e metodológica:**
   - Sempre distinga **Receita Bruta**, **Cancelamentos/Estornos** e **Receita Líquida**.
   - Na segmentação RFM, use **Monetary Líquido** (neutralizando compras totalmente estornadas no mesmo dia) e regras determinísticas sem desempate arbitrário por `CustomerID`.
   - Toda métrica citada em Markdown ou resumo deve ser derivada em tempo de execução das tabelas Gold (nunca copiada manualmente).

3. **Notebooks finos vs. `src/`:**
   - Toda lógica de ETL, agregações Gold e visualizações auditáveis mora em `src/online_retail/` com testes em `tests/`.
   - Notebooks em `notebooks/` são finos, pareados com Jupytext (`py:percent` ↔ `.ipynb`) e auditados via `scripts/read_outputs.py` (0 gráficos sem texto).

4. **Reprodutibilidade:**
   - Gerencie dependências via `pyproject.toml` e execute com `uv run`. Nunca commite dados (`data/`) nem `.env`.
