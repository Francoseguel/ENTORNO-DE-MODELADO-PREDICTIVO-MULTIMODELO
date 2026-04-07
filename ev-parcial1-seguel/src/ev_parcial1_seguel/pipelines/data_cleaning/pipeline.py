from kedro.pipeline import Pipeline, node, pipeline
from .nodes import limpiar_datos_maestro # El punto (.) es importante

def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=limpiar_datos_maestro,
                inputs={
                    "df": "envios_raw",
                    "columnas_fechas": "params:columnas_fechas_envios",
                    "columnas_strings": "params:columnas_strings_envios",
                },
                outputs="envios_cleaned",
                name="nodo_limpieza_envios",
            ),
        ]
    )