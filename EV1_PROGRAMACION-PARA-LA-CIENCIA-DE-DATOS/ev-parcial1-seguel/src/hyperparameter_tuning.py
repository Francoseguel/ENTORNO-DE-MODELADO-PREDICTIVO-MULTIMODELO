from sklearn.model_selection import GridSearchCV

def optimizar_hiperparametros_rf(pipeline_base, X_train, y_train, cv=5):
    """
    Ejecuta GridSearchCV para encontrar la mejor combinación estructural del árbol.
    """
    param_grid = {
        'regressor__n_estimators': [50, 100, 150],
        'regressor__max_depth': [None, 5, 10, 15],
        'regressor__min_samples_split': [2, 5]
    }
    
    grid_search = GridSearchCV(
        estimator=pipeline_base,
        param_grid=param_grid,
        cv=cv,
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    return grid_search