import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def limpiar_y_preparar_datos(df):
    """
    Realiza la limpieza inicial de los datos de logística.
    Remueve duplicados y corrige formatos de texto a números mixtos.
    """
    df_copia = df.copy()
    
    # 1. Eliminación de duplicados
    df_copia = df_copia.drop_duplicates()
    
    # 2. Corrección de tipos mixtos (reemplazo de comas y conversión forzada)
    columnas_num = ['peso_kg', 'volumen_m3', 'costo_envio', 'distancia_km']
    for col in columnas_num:
        if col in df_copia.columns:
            df_copia[col] = df_copia[col].astype(str).str.replace(',', '.').str.strip()
            df_copia[col] = pd.to_numeric(df_copia[col], errors='coerce')
            
    # 3. Imputación robusta por mediana para numéricos
    cols_numericas = df_copia.select_dtypes(include=['number']).columns
    df_copia[cols_numericas] = df_copia[cols_numericas].fillna(df_copia[cols_numericas].median())
    
    # 4. Imputación por moda para categóricos
    if 'tipo_carga' in df_copia.columns:
        df_copia['tipo_carga'] = df_copia['tipo_carga'].fillna(df_copia['tipo_carga'].mode()[0])
        
    return df_copia

def obtener_pipeline_preprocesamiento(columnas_numericas, columnas_categoricas):
    """
    Construye un ColumnTransformer de Scikit-learn para automatizar el
    escalamiento de números y la codificación One-Hot de categorías.
    """
    pipeline_numerico = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    pipeline_categorico = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocesador = ColumnTransformer(
        transformers=[
            ('num', pipeline_numerico, columnas_numericas),
            ('cat', pipeline_categorico, columnas_categoricas)
        ])
        
    return preprocesador