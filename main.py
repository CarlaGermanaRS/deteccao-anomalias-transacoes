import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# 1. Configurações de exibição e diretório
sns.set_theme(style="whitegrid")
os.makedirs("output", exist_ok=True)
print("🚀 Iniciando o pipeline de Detecção de Anomalias...")

# 2. Geração de Dados Sintéticos Realistas (Transações Bancárias)
np.random.seed(42)
n_normal = 5000
n_anomalies = 50

# Transações Normais: Valores baixos/médios, horários comerciais comerciais
normal_val = np.random.normal(loc=50, scale=30, size=n_normal)
normal_time = np.random.normal(loc=14, scale=3, size=n_normal) # Pico às 14h

# Transações Anômalas: Valores altíssimos ou horários na madrugada
anom_val = np.random.exponential(scale=800, size=n_anomalies) + 200
anom_time = np.random.uniform(low=0, high=5, size=n_anomalies) # 0h às 5h

# Montando o DataFrame
df_normal = pd.DataFrame({'valor': normal_val, 'hora_do_dia': normal_time, 'classe': 0})
df_anom = pd.DataFrame({'valor': anom_val, 'hora_do_dia': anom_time, 'classe': 1})
df = pd.concat([df_normal, df_anom]).sample(frac=1).reset_index(drop=True)

# Limpando valores negativos residuais da simulação
df['valor'] = df['valor'].clip(lower=0.01)
df['hora_do_dia'] = df['hora_do_dia'] % 24

print(f"📊 Dataset criado. Total: {len(df)} transações | Anomalias reais conhecidas: {n_anomalies}")

# 3. Divisão dos Dados e Escalonamento
X = df[['valor', 'hora_do_dia']]
y = df['classe']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Treinamento com Isolation Forest
# contamination define a proporção esperada de anomalias (aproximadamente 1%)
contamination_rate = n_anomalies / (n_normal + n_anomalies)

model = IsolationForest(contamination=contamination_rate, random_state=42, n_estimators=150)
model.fit(X_train_scaled)

# 5. Predição (O Isolation Forest retorna -1 para anomalias e 1 para dados normais)
test_preds = model.predict(X_test_scaled)
# Convertendo para a nossa escala (0 = normal, 1 = anomalia)
test_preds_converted = np.where(test_preds == -1, 1, 0)

# 6. Avaliação do Modelo
print("\n📋 RELATÓRIO DE PERFORMANCE DO MODELO:")
print(classification_report(y_test, test_preds_converted, target_names=['Normal', 'Anomalia']))

print(f"AUC-ROC Score: {roc_auc_score(y_test, test_preds_converted):.4f}")

# 7. Geração de Gráficos de Validação
plt.figure(figsize=(10, 5))
cm = confusion_matrix(y_test, test_preds_converted)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Anomalia'], yticklabels=['Normal', 'Anomalia'])
plt.title('Matriz de Confusão - Detecção de Transações')
plt.ylabel('Realidade')
plt.xlabel('Previsão do Modelo')
plt.tight_layout()
plt.savefig('output/matriz_confusao.png')
plt.close()

# Gráfico de Dispersão dos Resultados
plt.figure(figsize=(11, 6))
X_test_copy = X_test.copy()
X_test_copy['Previsao'] = np.where(test_preds_converted == 1, 'Anomalia Detectada', 'Normal')
sns.scatterplot(data=X_test_copy, x='hora_do_dia', y='valor', hue='Previsao', palette={'Normal': '#2ecc71', 'Anomalia Detectada': '#e74c3c'}, alpha=0.7)
plt.title('Dispersão de Transações Analisadas pelo Modelo')
plt.xlabel('Hora do Dia')
plt.ylabel('Valor da Transação (R$)')
plt.yscale('log') # Escala logarítmica para visualizar melhor a discrepância de valores
plt.tight_layout()
plt.savefig('output/dispersao_anomalias.png')
plt.close()

print("\n📈 Gráficos gerados e salvos com sucesso na pasta '/output'!")
print("✅ Execução concluída.")