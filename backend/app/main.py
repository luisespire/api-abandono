"""API del predictor de abandono de socios y su asistente.

Arrancar (desde la carpeta backend):   uvicorn app.main:app --reload
"""
import os
import uuid
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.asistente import crear_agente, extraer_resultado, texto_de
from app.esquema import Prediccion, Socio
from app.modelo import cargar_modelo, probabilidad_abandono

BACKEND = Path(__file__).resolve().parent.parent
# En tu PC lee backend/.env. En Render las variables se definen en el panel del servicio.
load_dotenv(BACKEND / ".env")
# En tu PC el frontend esta en ../frontend. En Docker se indica con la variable FRONTEND_DIR.
FRONTEND = Path(os.getenv("FRONTEND_DIR", BACKEND.parent / "frontend"))

# Límites para proteger el uso gratuito del modelo de IA (la página es pública y sin clave)
MAX_MENSAJES_DIA = int(os.getenv("MAX_MENSAJES_DIA", "200"))
MAX_MENSAJES_SESION = int(os.getenv("MAX_MENSAJES_SESION", "30"))

ml = {}  # modelo entrenado y su ficha
estado = {"agente": None, "dia": date.today(), "total_hoy": 0, "por_sesion": {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Se ejecuta UNA vez al arrancar: carga el modelo y el asistente en memoria
    ml["modelo"], ml["ficha"] = cargar_modelo()
    try:
        estado["agente"] = crear_agente(ml["modelo"], ml["ficha"])
    except Exception as error:  # sin clave del modelo de IA, el predictor sigue funcionando
        print("AVISO: el asistente no se pudo iniciar (¿falta la clave?):", repr(error))
    yield
    ml.clear()


app = FastAPI(title="API de abandono de socios", version="1.0", lifespan=lifespan)


class PreguntaAsistente(BaseModel):
    """Texto libre que escribe el usuario (o pega desde Handy)."""

    mensaje: str = Field(min_length=1, max_length=1000,
                         examples=["Socio de 2 visitas al mes, 3 quejas, plan básico y sin débito"])
    sesion_id: str | None = Field(default=None, max_length=64)


class RespuestaAsistente(BaseModel):
    """Lo que responde el asistente: texto, datos para el formulario y, si hay datos completos, el riesgo."""

    respuesta: str
    sesion_id: str
    campos: dict[str, Any] | None = None
    faltan: list[str] = Field(default_factory=list)
    prediccion: Prediccion | None = None


@app.get("/health")
def health():
    """Pregunta '¿estas vivo?'. Docker y Render la usan para saber si la API arranco bien."""
    return {"estado": "ok", "modelo_cargado": "modelo" in ml,
            "asistente_listo": estado["agente"] is not None}


@app.get("/model-info")
def model_info():
    """Version, variables y metricas del modelo."""
    return ml["ficha"]


@app.post("/predict", response_model=Prediccion)
def predict(socio: Socio):
    prob = probabilidad_abandono(ml["modelo"], ml["ficha"], socio.model_dump())
    return Prediccion(
        abandona=prob >= 0.5,
        probabilidad=round(prob, 3),
        version_modelo=ml["ficha"]["version_modelo"],
    )


@app.post("/asistente", response_model=RespuestaAsistente)
def asistente(pregunta: PreguntaAsistente):
    if estado["agente"] is None:
        raise HTTPException(
            503, "El asistente no está listo: falta configurar la clave del modelo de IA en el servidor."
        )

    # Contador diario (se reinicia al cambiar de día)
    if estado["dia"] != date.today():
        estado.update(dia=date.today(), total_hoy=0, por_sesion={})
    if estado["total_hoy"] >= MAX_MENSAJES_DIA:
        raise HTTPException(429, "Se alcanzó el límite de mensajes de hoy. Vuelve mañana.")

    sesion_id = pregunta.sesion_id or str(uuid.uuid4())
    if estado["por_sesion"].get(sesion_id, 0) >= MAX_MENSAJES_SESION:
        raise HTTPException(429, "Esta conversación llegó a su límite. Inicia una nueva.")

    try:
        resultado = estado["agente"].invoke(
            {"messages": [{"role": "user", "content": pregunta.mensaje}]},
            {"configurable": {"thread_id": sesion_id}},
        )
    except Exception as error:  # clave inválida, sin saldo o cuota agotada
        print("ERROR al llamar al asistente:", repr(error))
        raise HTTPException(502, "No pude consultar al asistente. Revisa la clave y los límites del servicio de IA.")

    estado["total_hoy"] += 1
    estado["por_sesion"][sesion_id] = estado["por_sesion"].get(sesion_id, 0) + 1
    analisis = extraer_resultado(resultado["messages"]) or {}
    return RespuestaAsistente(
        respuesta=texto_de(resultado["messages"][-1]),
        sesion_id=sesion_id,
        campos=analisis.get("campos") or None,
        faltan=analisis.get("faltan") or [],
        prediccion=analisis.get("prediccion"),
    )


# SIEMPRE al final: sirve la carpeta frontend/ en la ruta "/".
# Las rutas de arriba (/health, /predict, /asistente...) tienen prioridad.
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
