"""Asistente del predictor: convierte texto libre en datos del socio y explica el riesgo.

El riesgo NO lo calcula el modelo de lenguaje: lo calcula la herramienta `analizar_socio`
con el mismo modelo entrenado que usa /predict. El modelo de lenguaje solo extrae los datos
del texto, decide cuándo llamar a la herramienta y explica el resultado.
"""
import json
import os

from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from app.esquema import Socio, SocioParcial
from app.modelo import probabilidad_abandono

# Modelo gratuito de Google (Flash-Lite). Se cambia con la variable MODELO, sin tocar el código.
MODELO_POR_DEFECTO = "google_genai:gemini-3.5-flash-lite"
CAMPOS = list(SocioParcial.model_fields.keys())

ALIAS_PLAN = {
    "basico": "Basico", "básico": "Basico",
    "estandar": "Estandar", "estándar": "Estandar",
    "premium": "Premium",
}
ALIAS_SI_NO = {"si": "Si", "sí": "Si", "s": "Si", "no": "No", "n": "No"}

INSTRUCCIONES = """Eres el asistente del predictor de abandono de socios de un gimnasio.
Ayudas al personal a evaluar el riesgo de que un socio deje el gimnasio.

Reglas:
- Responde siempre en español, con frases claras y cortas.
- Cuando el usuario describa a un socio, extrae los datos del texto y llama a la herramienta
  analizar_socio. Pasa solo los datos que el usuario mencionó y deja vacío lo demás.
  Nunca inventes valores.
- Traduce el lenguaje natural a los valores exactos: plan = Basico, Estandar o Premium;
  pago_automatico = Si o No; la cuota y las cifras como números.
- Si la herramienta indica datos que faltan, pídelos en una sola pregunta concreta.
- Si la herramienta indica errores de rango, explícalos y pide la corrección.
- Presenta la probabilidad como una estimación del modelo, no como una certeza.
- Si preguntan qué tan confiable es el modelo, usa la herramienta ver_metricas.
- Si la pregunta no tiene relación con el predictor o con el gimnasio, responde en una frase
  y vuelve al tema."""


def _herramienta_analizar(pipe, ficha):
    """Crea la herramienta que valida los datos y calcula el riesgo con el modelo entrenado."""

    @tool
    def analizar_socio(
        visitas_mes: float | None = None,
        clases_grupales_mes: int | None = None,
        quejas_6m: int | None = None,
        cuota_mensual: float | None = None,
        meses_antiguedad: float | None = None,
        plan: str | None = None,
        pago_automatico: str | None = None,
    ) -> str:
        """Valida los datos de un socio y calcula su riesgo de abandono con el modelo entrenado.
        Pasa solo los datos que el usuario mencionó; los demás déjalos vacíos.
        plan: Basico, Estandar o Premium. pago_automatico: Si o No.
        La respuesta indica los datos que faltan y los errores de rango, si los hay."""
        recibidos = {
            "visitas_mes": visitas_mes,
            "clases_grupales_mes": clases_grupales_mes,
            "quejas_6m": quejas_6m,
            "cuota_mensual": cuota_mensual,
            "meses_antiguedad": meses_antiguedad,
            "plan": plan,
            "pago_automatico": pago_automatico,
        }
        recibidos = {k: v for k, v in recibidos.items() if v is not None}
        if isinstance(recibidos.get("plan"), str):
            recibidos["plan"] = ALIAS_PLAN.get(recibidos["plan"].strip().lower(), recibidos["plan"])
        if isinstance(recibidos.get("pago_automatico"), str):
            recibidos["pago_automatico"] = ALIAS_SI_NO.get(
                recibidos["pago_automatico"].strip().lower(), recibidos["pago_automatico"]
            )

        salida = {"campos": {}, "faltan": [], "errores": [], "prediccion": None}
        try:
            parcial = SocioParcial(**recibidos)
        except ValidationError as error:
            salida["errores"] = [
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()
            ]
            return json.dumps(salida, ensure_ascii=False)

        campos = parcial.model_dump(exclude_none=True)
        salida["campos"] = campos
        salida["faltan"] = [c for c in CAMPOS if c not in campos]
        if not salida["faltan"]:
            socio = Socio(**campos)  # validación completa, igual que /predict
            prob = probabilidad_abandono(pipe, ficha, socio.model_dump())
            salida["prediccion"] = {
                "abandona": prob >= 0.5,
                "probabilidad": round(prob, 3),
                "version_modelo": ficha["version_modelo"],
            }
        return json.dumps(salida, ensure_ascii=False)

    return analizar_socio


def _herramienta_metricas(ficha):
    """Crea la herramienta que explica qué tan confiable es el modelo."""

    @tool
    def ver_metricas() -> str:
        """Devuelve la precisión del modelo medida con datos de prueba (accuracy y roc_auc).
        Úsala cuando pregunten qué tan confiable o exacto es el modelo."""
        return json.dumps(
            {
                "metricas": ficha["metricas"],
                "variables": ficha["variables"],
                "version_modelo": ficha["version_modelo"],
            },
            ensure_ascii=False,
        )

    return ver_metricas


def crear_agente(pipe, ficha, modelo=None):
    """Crea el asistente.

    `modelo` puede ser un texto ("google_genai:gemini-3.5-flash-lite") o un objeto modelo
    (se usa en las pruebas). Si no se indica, se toma de la variable MODELO.
    """
    return create_agent(
        model=modelo or os.getenv("MODELO", MODELO_POR_DEFECTO),
        tools=[_herramienta_analizar(pipe, ficha), _herramienta_metricas(ficha)],
        system_prompt=INSTRUCCIONES,
        checkpointer=InMemorySaver(),  # la memoria de cada conversación (sesion_id)
    )


def extraer_resultado(mensajes):
    """Devuelve la última salida de analizar_socio del turno actual, o None.

    Se detiene al llegar al último mensaje del usuario para no tomar resultados de turnos anteriores.
    """
    for mensaje in reversed(mensajes):
        if getattr(mensaje, "type", "") == "human":
            break
        if getattr(mensaje, "name", None) == "analizar_socio":
            return json.loads(mensaje.content)
    return None


def texto_de(mensaje) -> str:
    """Saca el texto de la respuesta (algunos modelos la entregan en bloques)."""
    contenido = mensaje.content
    if isinstance(contenido, str):
        return contenido
    return "".join(b.get("text", "") for b in contenido if isinstance(b, dict))
