from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

def obtener_modelo_regresion(preprocesador, tipo='rf', depth=None, estimators=100):
    if tipo == 'lr':
        algoritmo = LinearRegression()
    else:
        algoritmo = RandomForestRegressor(max_depth=depth, n_estimators=estimators, random_state=42)
    return Pipeline(steps=[('preprocessor', preprocesador), ('regressor', algoritmo)])

def obtener_modelo_clasificacion(preprocesador, tipo='rf', depth=None, estimators=100):
    if tipo == 'dt':
        algoritmo = DecisionTreeClassifier(max_depth=depth, random_state=42)
    else:
        algoritmo = RandomForestClassifier(max_depth=depth, n_estimators=estimators, random_state=42)
    return Pipeline(steps=[('preprocessor', preprocesador), ('classifier', algoritmo)])