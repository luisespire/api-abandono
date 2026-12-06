"""Contratos de datos de la API: lo que se valida al entrar y lo que sale."""
from typing import Literal

from pydantic import BaseModel, Field


class Socio(BaseModel):
    """Los datos que debe enviar el cliente. Si algo no cumple, la API responde 422."""

    visitas_mes: float = Field(ge=0, le=31, examples=[3])
    clases_grupales_mes: int = Field(ge=0, le=60, examples=[0])
    quejas_6m: int = Field(ge=0, le=50, examples=[2])
    cuota_mensual: float = Field(ge=30, le=400, examples=[79])
    meses_antiguedad: float = Field(ge=0, le=120, examples=[4])
    plan: Literal["Basico", "Estandar", "Premium"] = Field(examples=["Basico"])
    pago_automatico: Literal["Si", "No"] = Field(examples=["No"])


class SocioParcial(BaseModel):
    """Igual que Socio, pero los campos son opcionales: el asistente puede no tener todos."""

    visitas_mes: float | None = Field(default=None, ge=0, le=31)
    clases_grupales_mes: int | None = Field(default=None, ge=0, le=60)
    quejas_6m: int | None = Field(default=None, ge=0, le=50)
    cuota_mensual: float | None = Field(default=None, ge=30, le=400)
    meses_antiguedad: float | None = Field(default=None, ge=0, le=120)
    plan: Literal["Basico", "Estandar", "Premium"] | None = None
    pago_automatico: Literal["Si", "No"] | None = None


class Prediccion(BaseModel):
    """Lo que responde la API."""

    abandona: bool
    probabilidad: float
    version_modelo: str
