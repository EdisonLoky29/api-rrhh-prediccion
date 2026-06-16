from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from typing import Dict, Any

# Inicializamos la aplicación FastAPI
app = FastAPI(
    title="API de Predicción de Rotación RRHH",
    description="Predice si un empleado está en riesgo de dejar la empresa."
)

modelo = joblib.load('modelo_rrhh.pkl')
columnas_entrenamiento = joblib.load('columnas_modelo.pkl')

# Definimos que la API recibirá un diccionario (JSON) con los datos del empleado
class EmpleadoData(BaseModel):
    datos: Dict[str, Any]

@app.post("/predecir_fuga")
def predecir_rotacion(empleado: EmpleadoData):
    # 1. Convertir el JSON recibido a un DataFrame de pandas
    df_entrada = pd.DataFrame([empleado.datos])
    
    # 2. Transformar las variables de texto a numéricas (igual que en el entrenamiento)
    df_entrada = pd.get_dummies(df_entrada)
    
    # 3. Alinear las columnas: asegura que la entrada coincida exactamente con lo que el modelo espera.
    # (Si faltan columnas que estaban en el entrenamiento, las llena con 0)
    df_entrada = df_entrada.reindex(columns=columnas_entrenamiento, fill_value=0)
    
    # 4. Generar la predicción y la probabilidad
    prediccion = modelo.predict(df_entrada)[0]
    probabilidad = modelo.predict_proba(df_entrada)[0][1] # Probabilidad de clase 1 (Renuncia)
    
    # 5. Estructurar la respuesta
    estado = "Alto riesgo de renuncia" if prediccion == 1 else "Empleado retenido (Bajo riesgo)"
    
    return {
        "resultado": estado,
        "probabilidad_de_renuncia": f"{probabilidad * 100:.2f}%"
    }