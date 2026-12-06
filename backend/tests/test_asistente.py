"""Pruebas del asistente sin internet ni clave: usan el modelo entrenado y un modelo de IA falso."""
import json
import unittest
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.asistente import _herramienta_analizar, crear_agente, extraer_resultado, texto_de
from app.modelo import cargar_modelo

DATOS_RIESGO_ALTO = {
    "visitas_mes": 2, "clases_grupales_mes": 0, "quejas_6m": 3,
    "cuota_mensual": 79, "meses_antiguedad": 3, "plan": "Basico", "pago_automatico": "No",
}


class ModeloFalso(BaseChatModel):
    """Imita al modelo de IA: devuelve, en orden, las respuestas que le demos."""

    respuestas: list[Any]
    turno: int = 0

    @property
    def _llm_type(self) -> str:
        return "falso"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        mensaje = self.respuestas[min(self.turno, len(self.respuestas) - 1)]
        self.turno += 1
        return ChatResult(generations=[ChatGeneration(message=mensaje)])

    def bind_tools(self, tools, **kwargs):
        return self


class PruebasHerramienta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe, cls.ficha = cargar_modelo()
        cls.herramienta = _herramienta_analizar(cls.pipe, cls.ficha)

    def test_datos_completos_dan_la_misma_prediccion_que_la_api(self):
        salida = json.loads(self.herramienta.invoke(DATOS_RIESGO_ALTO))
        self.assertEqual(salida["faltan"], [])
        self.assertTrue(salida["prediccion"]["abandona"])
        self.assertAlmostEqual(salida["prediccion"]["probabilidad"], 0.882, places=3)

    def test_acepta_texto_natural_y_normaliza_valores(self):
        datos = dict(DATOS_RIESGO_ALTO, plan="Básico", pago_automatico="no")
        salida = json.loads(self.herramienta.invoke(datos))
        self.assertEqual(salida["campos"]["plan"], "Basico")
        self.assertEqual(salida["campos"]["pago_automatico"], "No")

    def test_indica_los_datos_que_faltan(self):
        salida = json.loads(self.herramienta.invoke({"visitas_mes": 2, "plan": "Premium"}))
        self.assertIn("quejas_6m", salida["faltan"])
        self.assertIsNone(salida["prediccion"])

    def test_rechaza_valores_fuera_de_rango(self):
        salida = json.loads(self.herramienta.invoke(dict(DATOS_RIESGO_ALTO, visitas_mes=400)))
        self.assertTrue(any(e.startswith("visitas_mes") for e in salida["errores"]))
        self.assertIsNone(salida["prediccion"])


class PruebasAgente(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe, cls.ficha = cargar_modelo()

    def test_agente_llama_a_la_herramienta_y_devuelve_los_campos(self):
        llamada = AIMessage(content="", tool_calls=[{
            "name": "analizar_socio", "args": DATOS_RIESGO_ALTO, "id": "llamada-1"}])
        final = AIMessage(content="El socio tiene riesgo alto de abandono.")
        agente = crear_agente(self.pipe, self.ficha, modelo=ModeloFalso(respuestas=[llamada, final]))

        resultado = agente.invoke(
            {"messages": [{"role": "user", "content": "Socio de 2 visitas, 3 quejas, básico, sin débito"}]},
            {"configurable": {"thread_id": "prueba-1"}},
        )
        analisis = extraer_resultado(resultado["messages"])
        self.assertEqual(analisis["campos"]["plan"], "Basico")
        self.assertTrue(analisis["prediccion"]["abandona"])
        self.assertEqual(texto_de(resultado["messages"][-1]), "El socio tiene riesgo alto de abandono.")

    def test_no_reutiliza_resultados_de_turnos_anteriores(self):
        llamada = AIMessage(content="", tool_calls=[{
            "name": "analizar_socio", "args": DATOS_RIESGO_ALTO, "id": "llamada-1"}])
        final1 = AIMessage(content="Riesgo alto.")
        final2 = AIMessage(content="¿Quieres analizar otro socio?")
        agente = crear_agente(self.pipe, self.ficha,
                              modelo=ModeloFalso(respuestas=[llamada, final1, final2]))
        config = {"configurable": {"thread_id": "prueba-2"}}

        agente.invoke({"messages": [{"role": "user", "content": "Socio de riesgo alto"}]}, config)
        segundo = agente.invoke({"messages": [{"role": "user", "content": "Gracias"}]}, config)
        self.assertIsNone(extraer_resultado(segundo["messages"]))


if __name__ == "__main__":
    unittest.main()
