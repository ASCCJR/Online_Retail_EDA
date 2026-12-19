# E-commerce Analytics: Arquitetura Medalhão, EDA, RFM Líquido e Market Basket

<p align="center">
  <img src="assets/logo.png" alt="Online Retail EDA" width="180"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?style=flat-square&logo=astral&logoColor=white" alt="uv">
  <img src="https://img.shields.io/badge/Architecture-Medallion%20(Parquet)-F59E0B?style=flat-square" alt="Medallion">
  <img src="https://img.shields.io/badge/Notebooks-Jupytext%20py%3Apercent-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupytext">
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest">
</p>

<p align="center">
  <strong>Análise exploratória e de negócios sobre ~541 mil transações de um e-commerce internacional (UCI Online Retail), estruturada com arquitetura Medalhão real (Bronze → Silver → Gold) seguindo o <a href="https://github.com/ASCCJR/ds-ai-workflow">DS-AI Workflow</a>.</strong>
</p>

---

## Resumo Executivo

> Sobre **541.909 registros brutos** (Dez/2010–Dez/2011), a limpeza determinística na camada Silver (`531.092` transações válidas de produtos físicos, preservando `131.516` linhas de clientes convidados para não subestimar o faturamento global) consolidou **£10,25M em receita bruta**, **-£475,9k em estornos (4,64%)** e **£9,77M em receita líquida real**. Na camada Gold, **29,8% dos clientes ativos ("Campeões") geram 75,0% da receita líquida (£6,20M)**, enquanto **2 estornos totais no mesmo dia (12 e 16 minutos após a compra) concentram £245,7k (51,7% de todos os cancelamentos do ano)**.

<p align="center">
  <img src="assets/receita_temporal.png" alt="Receita Bruta vs Líquida e MoM em 2011" width="900">
</p>

---

## Arquitetura Medalhão (Bronze → Silver → Gold)

```mermaid
flowchart LR
    U["UCI Repository<br/>Online Retail.xlsx (541.909 linhas)"] --> B["data/bronze/<br/>Excel bruto imutável"]
    B --> S["data/silver/transactions_clean.parquet<br/>531.092 linhas (-5.268 duplicatas,<br/>-3.037 não-produtos, -1.058 preço≤0)<br/>Preserva has_customer_id e is_cancellation"]
    S --> G1["gold/monthly_kpis.parquet<br/>Bruta · Estornos · Líquida · MoM"]
    S --> G2["gold/country_kpis.parquet<br/>Receita & Cancelamento por país"]
    S --> G3["gold/rfm_customers.parquet<br/>RFM Líquido (4.324 ativos)"]
    S --> G4["gold/cancellation_products.parquet<br/>+ same_day_reversals.parquet"]
    S --> G5["gold/market_basket_pairs.parquet<br/>Co-ocorrência · Confiança · Lift"]

    S -.->|"Auditoria & EDA"| NB1["notebooks/01_eda_quality (.py ↔ .ipynb)"]
    G3 -.->|"Negócio, RFM & Basket"| NB2["notebooks/02_business_rfm_cancellations (.py ↔ .ipynb)"]
```

---

## Evolução da Arquitetura: Protótipo (v1) → Medalhão Modular (v2)

Este projeto nasceu como um notebook exploratório único (2,56 MB, 99 células) e foi evoluído para o padrão [**DS-AI Workflow**](https://github.com/ASCCJR/ds-ai-workflow) com ETL Medalhão testado em `pytest` e visualizações auditáveis em texto:

| Dimensão | Protótipo inicial (v1) | Arquitetura Medalhão atual (v2) | Ganho prático |
| :--- | :--- | :--- | :--- |
| **Camadas e performance** | Leitura direta do `.xlsx` via URL a cada execução (~50 s) | `Bronze` (.xlsx em cache) → `Silver`/`Gold` em **Parquet** via `calamine` | Notebooks carregam 531k linhas em **< 0,2 s** |
| **Qualidade de dados (`Silver`)** | Sem `drop_duplicates()`; filtro de `StockCode` usando textos de `Description`; `UnitPrice >= 0` | Remove **5.268 duplicatas**, **3.037 não-produtos** (`M`, `POST`, `DOT`, `D`, `BANK CHARGES`, `CRUK`, etc.) e **1.058 linhas `preço ≤ 0`** | Métricas de receita e volume livres de inflação artificial |
| **Clientes sem `CustomerID`** | 135 mil linhas descartadas logo no início | Preservadas com flag `has_customer_id` na Silver; filtradas só no RFM Gold | Receita global completa (**+£1,51M** de vendas de convidados não perdidos) |
| **RFM e estornos de £245k** | Monetary bruto (contava compras canceladas minutos depois) + `rank(method='first')` + 24,5% em `"Outros"` | **Monetary Líquido** (exclui 10 contas 100% estornadas) + scores determinísticos + **100% de cobertura em 5 segmentos claros** | Segmentação fiel à receita real e reproduzível |
| **Consistência de KPIs** | Números copiados manualmente no Markdown (divergências entre seções) | Todos os resumos e tabelas gerados em tempo de execução a partir da Gold (`experiments/kpi_summary.json`) | Fonte única de verdade entre código, gráficos e texto |
| **Cobertura das perguntas** | Cancelamento por país e Market Basket pendentes; eixos hardcoded no gráfico de AOV | **Todas as 6 perguntas respondidas**, eixos corrigidos e `0` gráficos sem texto no `read_outputs.py` (vs. `19` na v1) | Análise completa, auditável e coberta por `pytest` (4/4) |

---

## Principais Insights e Descobertas

### 1. Auditoria de Cancelamentos e os Estornos de -£245,7k no Mesmo Dia
- **Eventos atípicos (51,7% de todo o valor cancelado no ano):** a tabela `gold/same_day_reversals.parquet` comprovou que as duas maiores perdas — `PAPER CRAFT , LITTLE BIRDIE` (`-£168.469,60`, cliente `16446`) e `MEDIUM CERAMIC TOP STORAGE JAR` (`-£77.183,60`, cliente `12346`) — tiveram compras idênticas canceladas **12 e 16 minutos depois**, respectivamente.
- **Problema operacional crônico:** no dia a dia, `REGENCY CAKESTAND 3 TIER` lidera em frequência (**180 ocorrências**, `-£9.697,05`), seguido por `JAM MAKING SET WITH JARS` (87) e `SET OF 3 CAKE TINS PANTRY DESIGN` (73).

<p align="center">
  <img src="assets/top_produtos_cancelados.png" alt="Cancelamentos Crônicos vs Maior Impacto Financeiro" width="900">
</p>

### 2. Segmentação RFM Líquida (4.324 Clientes Ativos)
- **Campeões (`29,8%` = 1.290 clientes):** concentram **75,0% da receita líquida (`£6,20M`)**, com mediana de 6 pedidos e £2.142 por cliente.
- **Em Risco — Alto Valor (`19,5%` = 842 clientes):** somam **£1,27M (`15,4%`)** em receita histórica e mediana de 96 dias sem comprar — prioridade máxima de reativação.
- **Hibernando (`30,1%` = 1.300 clientes):** representam apenas **4,4%** da receita (`£362,7k`).

<p align="center">
  <img src="assets/segmentacao_rfm.png" alt="Segmentação RFM Líquida" width="850">
</p>

### 3. Mercados Internacionais e Cancelamentos por País
- O **Reino Unido** concentra **84,8%** da receita líquida (`£8,28M`, taxa de cancelamento de `5,08%`).
- Fora do UK, lideram **Netherlands** (`£283,5k`, cancelamento de apenas `0,14%`), **EIRE** (`£259,4k`, `4,24%`), **Germany** (`£200,6k`, `2,32%`), **France** (`£182,1k`, `1,31%`) e **Australia** (`£136,9k`, `0,86%`). Entre os Top 10 internacionais, **Spain** apresenta a maior taxa de cancelamento sobre receita (`7,11%`).

<p align="center">
  <img src="assets/paises_e_cancelamentos.png" alt="Mercados Internacionais e Taxa de Cancelamento por País" width="900">
</p>

### 4. Sazonalidade, Janelas de Pico e AOV por Hora
- **Sazonalidade 2011 (11 meses completos, Dez/2011 parcial até dia 09):** menor receita líquida em **Abril (`£482,0k`)**, forte retomada em **Maio (`+51,6%` MoM)** e explosão no Q4 com **Setembro (`+44,2%` MoM)** e pico em **Novembro (`£1,43M`, `+34,4%` MoM)**.
- **Dia × Hora e AOV:** maior volume entre **10h e 15h** (pico às **12h**, `£1,41M`), ausência completa de faturamento aos **sábados**, e maior ticket médio (AOV) nos pedidos da **manhã (`£570,02`)** e **noite (`£583,11`)** em comparação à **tarde (`£488,53`)**.

<p align="center">
  <img src="assets/heatmap_dia_hora.png" alt="Heatmap Dia x Hora e Ticket Médio por Hora" width="900">
</p>

### 5. Market Basket — Oportunidades de Cross-Sell
- **`JUMBO BAG PINK POLKADOT` + `JUMBO BAG RED RETROSPOT`**: **513 faturas** juntas (confiança **62,9%**, **lift 7,2×**).
- **Linha `REGENCY TEACUP AND SAUCER` (Green / Roses / Pink)**: até **76,3% de confiança** e **lift de 22,9×** — oportunidade imediata de kits e recomendação no carrinho.

<p align="center">
  <img src="assets/market_basket.png" alt="Top 10 Pares Comprados Juntos (Market Basket)" width="850">
</p>

---

## Estrutura do Repositório

```text
Online_Retail_EDA/
├── .agents/
│   ├── rules/ds-workflow.md                        # Contrato Medalhão + integridade financeira
│   └── skills/jupytext-notebooks/
│       ├── SKILL.md                                # Fluxo Jupytext + visualizações auditáveis
│       └── scripts/
│           ├── read_outputs.py                     # Auditoria limpa de .ipynb
│           └── profile_data.py                     # Perfilamento rápido de Parquet/CSV
├── assets/                                         # Logo e 5 gráficos exportados pelos notebooks
├── data/                                           # Camadas Medalhão (.gitignore; rebaixável)
│   ├── bronze/                                     # Online_Retail.xlsx (UCI original)
│   ├── silver/                                     # transactions_clean.parquet (531.092 linhas)
│   └── gold/                                       # 6 tabelas analíticas em Parquet
├── experiments/
│   └── kpi_summary.json                            # Resumo auditável de todos os KPIs
├── notebooks/                                      # Notebooks finos pareados (Jupytext py:percent)
│   ├── 01_eda_quality.py / .ipynb                  # 0 erros · 0 gráficos sem texto
│   └── 02_business_rfm_cancellations.py / .ipynb   # 0 erros · 0 gráficos sem texto
├── src/online_retail/
│   ├── etl.py                                      # Download UCI + Bronze -> Silver
│   ├── gold.py                                     # KPIs mensais/país, RFM líquido, estornos e Basket
│   └── viz.py                                      # Visualizações auditáveis (gráfico + resumo + tabela)
├── tests/test_retail_pipeline.py                   # Testes de qualidade, contabilidade, RFM e Basket
├── pyproject.toml
└── .python-version
```

---

## Como Reproduzir com `uv`

Dataset público: [Online Retail Dataset — UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/online+retail) (baixado automaticamente para `data/bronze/`).

```bash
# 1. Instalar dependências (Python 3.12)
uv sync

# 2. Executar pipeline Medalhão completo (Bronze -> Silver -> Gold)
uv run python -m online_retail.etl

# 3. Executar notebooks em kernel limpo e auditar saídas
uv run jupytext --from py:percent --to notebook --set-kernel python3 --execute notebooks/01_eda_quality.py
uv run jupytext --from py:percent --to notebook --set-kernel python3 --execute notebooks/02_business_rfm_cancellations.py
uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks

# 4. Rodar testes e lint
uv run pytest -v
uv run ruff check src tests notebooks
```

---

## Autor

**Antonio Sergio Castro de Carvalho Junior**
- [GitHub](https://github.com/ASCCJR)
- [LinkedIn](https://linkedin.com/in/ASCCJR)
