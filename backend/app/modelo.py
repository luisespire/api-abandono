"""Carga el modelo entrenado y calcula la probabilidad de abandono.

Lo usan la API (/predict) y el asistente (herramienta analizar_socio), para que
las dos respuestas salgan del mismo cálculo.
"""
import json
from pathlib import Path

import joblib
import pandas as pd

BACKEND = Path(__file__).resolve().parent.parent
MODELOS = BACKEND / "models"


def cargar_modelo(carpeta: Path = MODELOS):
    """Devuelve (pipeline entrenado, ficha con versión, variables y métricas)."""
    pipe = joblib.load(carpeta / "modelo.joblib")
    ficha = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
    return pipe, ficha


def probabilidad_abandono(pipe, ficha: dict, datos: dict) -> float:
    """Probabilidad (0 a 1) de que el socio abandone. `datos` tiene las 7 variables."""
    X = pd.DataFrame([datos])[ficha["variables"]]  # misma tabla de 1 fila que al entrenar
    return float(pipe.predict_proba(X)[0, 1])
