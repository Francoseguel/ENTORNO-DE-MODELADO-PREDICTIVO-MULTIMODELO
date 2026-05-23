import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from sklearn.model_selection import cross_val_score

def evaluar_regresion(y_real, y_pred):
    """Calcula métricas base para el bloque de regresión."""
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    r2 = r2_score(y_real, y_pred)
    return {"RMSE": rmse, "R2": r2}

def evaluar_clasificacion(y_real, y_pred):
    """Calcula métricas base para el bloque de clasificación."""
    acc = accuracy_score(y_real, y_pred)
    return {"Accuracy": acc}

def ejecutar_validacion_cruzada(modelo, X, y, cv=5):
    """
    Ejecuta una validación cruzada robusta de 5 bloques (K-Fold)
    y retorna los valores de RMSE para cada iteración.
    """
    # Scikit-learn devuelve el MSE negativo por convención de optimización
    scores = cross_val_score(modelo, X, y, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    
    # Convertimos los valores a RMSE positivo real
    rmse_scores = np.sqrt(-scores)
    return rmse_scores