
# Registro de decisiones

| Fecha | Decisión | Alternativas consideradas | Motivo |
|---|---|---|---|
| 2026-12-04 | Clasificación de eventos acústicos urbanos | Tutor multimodal, detección visual y reconocimiento de acciones | Relevancia social, disponibilidad de datos y viabilidad técnica |
| 2026-12-04 | Artículo científico PANNs | Audio Spectrogram Transformer (AST) | Disponibilidad de código y pesos preentrenados |
| 2026-12-04 | Modelo PANNs CNN10 | CNN14 y AST | Menor tamaño y requerimientos computacionales previstos |
| 2026-12-04 | Dataset UrbanSound8K | AudioSet y recopilación de datos propios | Datos etiquetados y particiones predefinidas |
| 2026-12-04 | Fine-tuning parcial | Entrenamiento desde cero y ajuste completo | Transferencia de aprendizaje y reducción del costo computacional |
| 2026-12-04 | Qwen2.5-1.5B-Instruct + RAG | LLM sin RAG y agentes | Generación contextualizada y respaldo documental |
| 2026-12-04 | Google Colab con GPU T4 | CPU local y servidor dedicado | Accesibilidad y reducción de costos |
| 2026-12-04 | Mantener los folds originales | Partición aleatoria | Reducir el riesgo de fuga de datos |
| 2026-12-04 | Interfaz Gradio | Streamlit y aplicación web personalizada | Facilidad de integración y demostración |
| 2026-12-04 | Verificación humana de alertas | Respuesta completamente automatizada | Reducir riesgos derivados de clasificaciones incorrectas |

**Nota:** Las decisiones corresponden a la planificación inicial del CP1. La viabilidad computacional, las licencias pendientes y el rendimiento de los modelos serán verificados durante las siguientes etapas. El artículo base y la estrategia de ajuste están sujetos a validación del docente.
