# 🛡️ Detecção Inteligente de Anomalias em Transações Financeiras

Este repositório contém um projeto completo de Machine Learning focado na **detecção de fraudes e anomalias em transações financeiras**, utilizando uma abordagem não-supervisionada através do algoritmo **Isolation Forest**.

O objetivo principal é mitigar os desafios do altíssimo desbalanceamento de classes, comum em cenários reais do mercado financeiro, onde transações fraudulentas representam uma fração minúscula do total operado.

## 🛠️ Tecnologias Utilizadas
* **Python 3**
* **Pandas & NumPy:** Manipulação de dados e engenharia de atributos.
* **Scikit-Learn:** Algoritmo `Isolation Forest` e métricas de desempenho.
* **Matplotlib & Seaborn:** Visualização de dados e matrizes de decisão.

## 📈 Detalhes de Modelagem & Performance
Diferente de abordagens tradicionais que buscam definir o que é uma fraude, o **Isolation Forest** funciona isolando as observações que se distanciam do comportamento médio do ecossistema. 

### Principais Métricas Avaliadas:
* **Precision-Recall & F1-Score:** Foco absoluto no equilíbrio de falsos positivos para não bloquear clientes legítimos acidentalmente.
* **Área sob a Curva ROC (AUC-ROC):** Medição da capacidade de separação estatística do modelo.

Os gráficos estatísticos de comportamento e a **Matriz de Confusão** são gerados de forma automatizada pelo script e salvos diretamente no diretório `/output`.

## 🚀 Como Rodar este Projeto Localmente

1. **Clone o repositório:**
```bash
git clone [https://github.com/SEU_USUARIO/NOME_DO_REPOSITORIO.git](https://github.com/SEU_USUARIO/NOME_DO_REPOSITORIO.git)
cd NOME_DO_REPOSITORIO