from typing import Dict
from kedro.pipeline import Pipeline
from ev_parcial1_seguel.pipelines import data_cleaning as dc

def register_pipelines() -> Dict[str, Pipeline]:
    pipeline_limpieza = dc.create_pipeline()
    
    return {
        "__default__": pipeline_limpieza,
        "limpieza": pipeline_limpieza
    }