# 🛒 E-commerce Analytics: EDA, Segmentação RFM e Churn

<p align="center">
  <img src="logo.png" alt="LH Nautical" width="180"/>
</p>

<p align="center">
  <strong>Análise exploratória orientada a negócios de um e-commerce internacional (UK), cobrindo desde a inspeção dos dados até recomendações estratégicas com KPIs mensuráveis.</strong>
</p>

---


<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python 3.12"/>
  <img src="https://img.shields.io/badge/Pandas-2.2.2-150458?logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Seaborn-0.13.2-4C72B0?logo=python&logoColor=white" alt="Seaborn"/>
</p>

<p align="center">
  <img src="receita_temporal.png" alt="Receita ao longo de 2011" width="800">
</p>

## 📌 Contexto do Negócio

O CEO de um e-commerce baseado no Reino Unido — que atende mais de 37 países — está preocupado com a **estagnação da receita** e uma **alta taxa de cancelamento de pedidos**. Esta análise investiga ~541 mil transações (Dez/2010 – Dez/2011) para responder:

- 📈 Qual é o padrão de sazonalidade da receita e quando intensificar marketing?
- 💎 Quem são os clientes mais valiosos e quais estão em risco de churn?
- 📉 Qual é o impacto financeiro real dos cancelamentos?
- ⚠️ Quais produtos geram mais prejuízo por devoluções?

## 📊 Principais Insights e Descobertas

1. **Alarme Financeiro**: Duas transações únicas somam **-£245k de prejuízo** — uma anomalia grave que indica provável erro de sistema ou fraude.
2. **A Regra do 70/30 (RFM)**: Apenas 30% dos clientes (os "Campeões") geram **73% de toda a receita** da empresa. A retenção desse grupo é a prioridade nº 1.

<p align="center">
  <img src="segmentacao_rfm.png" alt="Distribuição dos Segmentos RFM" width="800">
</p>

3. **Produto Problemático**: O item `REGENCY CAKESTAND 3 TIER` lidera os cancelamentos crônicos (181 ocorrências). Seguindo de outros itens que geram grandes prejuízos por devoluções frequentes.

<p align="center">
  <img src="top_produtos_cancelados.png" alt="Top 10 Produtos com maior evasão de receita" width="800">
</p>

4. **Sazonalidade Extrema**: O pico de vendas ocorre entre Setembro e Novembro (crescimento MoM de aproximadamente +48% em Setembro). Abril é o mês de menor faturamento.
5. **Manhã vs. Tarde**: A tarde tem maior volume, mas a manhã concentra o maior ticket médio por transação.

## 🛠️ Pipeline da Análise

```mermaid
graph TD;
    A[Carregamento] --> B[Inspeção e Limpeza];
    B --> C[EDA Univariada/Bivariada];
    C --> D[Feature Engineering];
    D --> E[Análise de Negócios & RFM];
    E --> F[Insights & Recomendações];
```

## 📦 Dataset

**Online Retail Dataset** — [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/online+retail)

| Métrica | Valor |
|---|---|
| **Registros brutos** | 541.909 |
| **Período** | Dez/2010 – Dez/2011 |
| **Países** | 38 |
| **Produtos únicos** | ~4.000 |
| **Clientes únicos** | ~4.300 (após limpeza) |

## 💻 Como Executar

```bash
git clone https://github.com/ASCCJR/Online_Retail_EDA.git
cd Online_Retail_EDA
pip install -r requirements.txt
```

Abra `online_retail_eda.ipynb` no Jupyter ou Google Colab. O dataset é carregado diretamente da UCI (requer internet).

## 🗂️ Estrutura do Repositório

```
├── online_retail_eda.ipynb      # Notebook principal
├── README.md                    # Este arquivo
├── requirements.txt             # Dependências do projeto
├── receita_temporal.png         # Gráfico Sazonalidade
├── segmentacao_rfm.png          # Gráfico de Segmentação
└── top_produtos_cancelados.png  # Gráfico Prejuízos de Cancelamento
```

## 👨‍💻 Autor

**Antonio Sergio Castro de Carvalho Junior**
- [GitHub](https://github.com/ASCCJR)
- [LinkedIn](https://linkedin.com/in/ASCCJR)
