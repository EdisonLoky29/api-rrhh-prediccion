import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Cargar los datos de entrenamiento
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')

# 2. Limpieza básica y preparación
# Eliminamos columnas que no aportan valor predictivo (siempre son iguales o son IDs puros)
columnas_inutiles = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df = df.drop(columns=columnas_inutiles)

# Convertimos nuestra variable objetivo 'Attrition' (Renuncia) a números: Yes = 1, No = 0
df['Attrition'] = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)

# Separamos la variable objetivo (Y) de las características (X)
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Convertimos las variables de texto (categóricas, como Departamento o Género) a numéricas
# Esto es vital porque los modelos matemáticos no entienden palabras, solo números.
X = pd.get_dummies(X)

# Guardamos la lista de columnas exactas que usamos para entrenar.
# Esto es CRÍTICO para el Paso 3, porque la API necesitará saber qué variables pedir.
columnas_entrenamiento = list(X.columns)
joblib.dump(columnas_entrenamiento, 'columnas_modelo.pkl')

# 3. Dividir los datos en conjunto de entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Entrenar el modelo
# Usamos un "Bosque Aleatorio" (Random Forest), que es excelente y muy robusto para datos tabulares de RRHH.
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 5. Evaluar el modelo rápidamente
predicciones = modelo.predict(X_test)
precision = accuracy_score(y_test, predicciones)
print(f"Modelo entrenado con una precisión del: {precision * 100:.2f}%")

# 6. Exportar el modelo
joblib.dump(modelo, 'modelo_rrhh.pkl')
print("Modelo guardado exitosamente como 'modelo_rrhh.pkl'")