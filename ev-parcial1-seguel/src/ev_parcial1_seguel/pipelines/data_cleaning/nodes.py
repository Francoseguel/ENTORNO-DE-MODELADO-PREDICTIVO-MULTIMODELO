import pandas as pd
import numpy as np

def limpiar_datos_maestro(df: pd.DataFrame, columnas_fechas: list, columnas_strings: list) -> pd.DataFrame:
    """Nodo que orquesta tus funciones originales."""
    df = eliminar_duplicados(df)
    df = estandarizar_fechas(df, columnas_fechas)
    df = limpiar_strings(df, columnas_strings)
    df = tratar_nulos(df, estrategia="median")
    return df

def eliminar_duplicados(df: pd.DataFrame) -> pd.DataFrame:
    n_antes = len(df)
    df = df.drop_duplicates()
    print(f"Duplicados eliminados: {n_antes - len(df)}")
    return df

def estandarizar_fechas(df: pd.DataFrame, columnas: list) -> pd.DataFrame:
    for col in df.columns:
        if col in columnas:
            df[col] = pd.to_datetime(df[col], dayfirst=True, errors="coerce")
    return df

def limpiar_strings(df: pd.DataFrame, columnas: list) -> pd.DataFrame:
    for col in df.columns:
        if col in columnas:
            df[col] = df[col].astype(str).str.strip().str.title()
    return df

def tratar_nulos(df: pd.DataFrame, estrategia: str = "median") -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number]).columns
    cat = df.select_dtypes(include=["object"]).columns
    if estrategia == "median":
        df[num] = df[num].fillna(df[num].median())
    # Nota: esto fallará si la columna está 100% vacía (sin moda)
    df[cat] = df[cat].fillna(df[cat].mode().iloc[0])
    return df