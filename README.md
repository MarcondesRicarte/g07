# g07 – SIAAR: Sistema Inteligente de Alertas Acústicas de Riesgo

**Sistema inteligente de alerta temprana basado en aprendizaje profundo y generación aumentada por recuperación para la detección de eventos acústicos de riesgo urbano**

Especialización en Ciencia de Datos · Inteligencia Artificial · UPeU

| Campo | Descripción |
|---|---|
| Grupo | g07 |
| Integrantes | Jorge Ricardo Chambilla Araca (@JorgeAdrian2030) |
| Cliente | Centro municipal de monitoreo urbano de Tacna (escenario institucional representativo, sin convenio formal; propuesta propia). |
| Modalidad | Multimodal (audio y texto) |
| Estado | CP1 ☐ (propuesta preparada para revisión) · CP2 ☐ · Artículo ☐ · CP3 ☐ · CP4 ☐ · Final ☐ |

## 1. Problema y cliente (CP1)

La inseguridad ciudadana es un fenómeno complejo de solución multisectorial. Intervienen factores sociales, económicos, políticos, culturales, legales y tecnológicos, cuyas relaciones pueden analizarse desde la Teoría General de Sistemas (TGS). La tecnología constituye un componente complementario de la prevención, detección y atención de incidentes, no una solución integral al fenómeno.

En situaciones de emergencia, las comunicaciones convencionales pueden verse limitadas cuando las personas no pueden reportar oportunamente un incidente. Diferenciar posibles disparos de otros sonidos urbanos representa un desafío de reconocimiento acústico. Se propone explorar un mecanismo automatizado que facilite la detección y comunicación de eventos candidatos para su verificación humana. No se afirma que exista una deficiencia institucional medida en Tacna.

**Evidencia inicial (EV-001).** La propuesta se sustenta en el relato del autor y en su trayectoria de más de veinte años en diferentes áreas y especialidades de la Policía Nacional del Perú y áreas adscritas al MININTER, incluyendo actividades de criminalística, desarrollo de proyectos, observación, análisis y recopilación de información de hechos delictuosos. Esta experiencia motiva el proyecto, pero no constituye una medición de tiempos de respuesta ni una entrevista institucional. Se prevé consultar a representantes del público objetivo.

**Cliente y usuario:** centro municipal de monitoreo urbano de Tacna, como escenario representativo; el usuario directo es el operador que requiere información preliminar verificable y comprensible. Los beneficiarios indirectos son ciudadanos, comerciantes y familias; serenazgo y PNP son actores institucionales potenciales.

**Objetivo general:** desarrollar y evaluar un prototipo de clasificación de eventos acústicos urbanos con ajuste fino de un modelo preentrenado y generación de reportes contextualizados mediante RAG, como apoyo a la verificación humana de alertas.

**Objetivos específicos:** preparar datos sin fuga; adaptar el modelo; comparar línea base y ajuste fino; implementar y evaluar RAG; integrar y evaluar el prototipo funcional.

**Alcance:** clasificación de diez clases acústicas, comparación experimental, alertas preliminares, reportes con referencias, pruebas de seguridad y evaluación de uso. Se excluyen redes físicas de sensores, reconocimiento biométrico, seguimiento de personas, decisiones policiales automáticas y despliegue institucional. No se pretende demostrar reducción de criminalidad ni de tiempos de respuesta policial.

**PEAS del agente/aplicación**

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| F1 macro, precisión y recall por clase, fidelidad documental, latencia y éxito de tareas | Grabaciones acústicas urbanas y escenario representativo de monitoreo | Clasificación, alertas digitales, reportes e interfaz gráfica | Archivos WAV y metadatos opcionales del evento |

**Documentación del CP1:** [Propuesta completa en PDF](docs/CP1_SIAAR.pdf) · [Referencias y recursos](docs/referencias.md). Enlaces previstos para los archivos que se cargarán en esta entrega.

## 2. Artículo científico base (CP1 · validado por el profesor)

- **Referencia:** Kong, Q., Cao, Y., Iqbal, T., Wang, Y., Wang, W., & Plumbley, M. D. (2020). PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 28, 2880–2894. https://doi.org/10.1109/TASLP.2020.3030497
- **Idea central:** redes neuronales preentrenadas en AudioSet que transfieren representaciones acústicas a nuevas tareas de reconocimiento de audio.
- **Qué reproducimos o adaptamos:** CNN10 como extractor preentrenado, nuevo clasificador de diez clases y ajuste fino parcial sobre UrbanSound8K. Se propone integrar RAG como contribución tecnológica; la originalidad científica requiere revisar antecedentes.
- **Estado:** artículo propuesto; validación del profesor pendiente. Presentación prevista: 20/12/2026.

### Modelo preentrenado y viabilidad técnica (CP1)

| Elemento | Selección preliminar |
|---|---|
| Modelo | PANNs CNN10; preentrenado en AudioSet (527 categorías multietiqueta) |
| Pesos | `Cnn10_mAP=0.380.pth` (25,2 MB según ficha preliminar); [Zenodo](https://zenodo.org/records/3960586) |
| Código | [Repositorio oficial](https://github.com/qiuqiangkong/audioset_tagging_cnn), MIT |
| Entrada | Audio mono a 32 kHz; FFT 1024 muestras, salto 320, 64 bandas Mel |
| Adaptación | Clasificador multiclase de diez categorías; último bloque convolucional y capa densa ajustables |
| Parámetros | Aproximadamente 5,2 millones originales; 5 130 para la nueva capa; aproximadamente 3,8 millones ajustables en M1, pendiente de conteo |
| Entorno | Google Colab, GPU T4 si disponible, Python, PyTorch, TorchLibrosa, NumPy, Pandas, scikit-learn |
| Memoria | 2–6 GB estimados para CNN10 |
| Tiempo por partición | Línea base: 10–45 min; ajuste parcial: 30–120 min |
| Volumen | 8 732 audios disponibles; ocho de diez folds previstos para entrenamiento por iteración |
| Contingencia | Reducir lote, épocas y capas ajustables; guardar checkpoints; ejecutar LLM por separado o cuantizado |

Los tiempos, memoria y conteos aproximados son estimaciones de planificación, no resultados medidos. Está pendiente descargar y cargar pesos, confirmar licencia específica, verificar GPU, ejecutar inferencia y un lote de entrenamiento, y medir memoria y tiempo. El mAP 0,380 corresponde al preentrenamiento en AudioSet, no al desempeño de SIAAR.

## 3. Datos (CP2)

**Plan preliminar del CP1; preparación y evaluación pendientes.**

UrbanSound8K (Salamon, Jacoby y Bello, 2014): 8 732 fragmentos WAV etiquetados de hasta cuatro segundos, diez clases y diez folds predefinidos, con metadatos CSV. Licencia declarada del dataset: CC BY-NC 3.0 (uso no comercial). [Fuente y descarga oficial](https://urbansounddataset.weebly.com/urbansound8k.html).

Clases: aire acondicionado, claxon, niños jugando, ladridos, taladro, motor al ralentí, disparos, martillo neumático, sirenas y música callejera. La clase `gun_shot` tiene 374 muestras (4,28 %), lo cual motiva evaluación por clase.

Se prevé conversión a mono, remuestreo y representación log-Mel. Se conservarán los folds originales y se auditará `fsID` para prevenir fuga de datos. Protocolo objetivo: diez iteraciones con ocho folds de entrenamiento, uno de validación y uno de prueba. Alternativa según recursos: folds 1–8 entrenamiento, 9 validación y 10 prueba; sin afirmar comparabilidad directa con validación cruzada completa. Se documentará cualquier posible solapamiento con el preentrenamiento.

La descarga completa está pendiente. No se subirán los datos completos al repositorio; las instrucciones se documentarán en `data/README.md`. Se usarán datos autorizados y se reconocerán las limitaciones de representatividad local.

## 4. Línea base (CP2)

Plan: congelar el extractor CNN10 y entrenar únicamente una nueva capa de clasificación de diez categorías. No se ajustarán los parámetros preentrenados en M0. Se utilizarán las mismas particiones de prueba que en M1.

| Modelo | F1 macro | Recall de la clase gun_shot | Observaciones |
|---|---|---|---|
| M0: CNN10 congelado + clasificador nuevo | Pendiente | Pendiente | Sin evaluación ejecutada |

Se reportarán también accuracy, precisión y F1 por clase, matriz de confusión y análisis de errores.

## 5. Mejora sobre la línea base (CP3)

**Mejora propuesta (pendiente de acuerdo con el profesor):** ajuste fino parcial del último bloque convolucional y capa densa, comparado con M0.

| Configuración inicial | M0 | M1 |
|---|---|---|
| Épocas máximas | 15 | 20 |
| Batch size | 32 | 16 |
| Learning rate | 0,001 | 0,0001 |
| Optimizador / pérdida | AdamW / CrossEntropy | AdamW / CrossEntropy |
| Early stopping | 5 épocas | 5 épocas |

| Modelo / versión | F1 macro | Recall gun_shot | Δ vs. línea base |
|---|---|---|---|
| Línea base M0 | Pendiente | Pendiente | — |
| Con la mejora M1 | Pendiente | Pendiente | Pendiente |

Los hiperparámetros son iniciales y se validarán sin utilizar datos de prueba para ajustar el modelo. Los detalles y evidencias se registrarán en `docs/experiments.md`.

## 6. Aplicación con LLM/VLM: RAG y/o agentes (CP4)

**Arquitectura prevista en CP1, aún no implementada.**

```mermaid
flowchart TD
    A[Audio WAV y metadatos opcionales] --> B[Preprocesamiento]
    B --> C[PANNs CNN10 ajustado]
    C --> D[Clase candidata y puntuación]
    D --> E[Alerta preliminar en interfaz Gradio]
    D --> F[Consulta de recuperación RAG]
    G[Corpus documental autorizado] --> H[Fragmentación y embeddings]
    H --> I[Índice vectorial FAISS]
    I --> F
    F --> J[LLM con contexto recuperado]
    D --> J
    J --> K[Reporte con referencias]
    K --> L[Verificación humana]
    E --> L
```

- LLM previsto: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), inferencia en castellano.
- Embeddings: [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2); recuperación FAISS; Python y Transformers; interfaz Gradio.
- Corpus independiente del dataset: documentación técnica, fuentes públicas y procedimientos autorizados de registro y verificación. Selección definitiva, permisos y versiones pendientes.
- Ejemplo de uso previsto: el operador ingresa un archivo WAV, recibe una clase candidata y un reporte contextualizado con referencias. El resultado no confirma un delito. El operador verifica el evento.
- Evaluación: comparar el mismo LLM con y sin RAG en los mismos casos; Recall@k de recuperación, fidelidad, relevancia y afirmaciones no sustentadas. Evaluar también latencia, éxito de tareas, inyección de prompts y opinión de un representante del público objetivo.

## 7. Resultados, riesgos y limitaciones (Final)

No existen todavía resultados experimentales ni un prototipo desplegado.

Riesgos preliminares y controles: falsos positivos y negativos (análisis de errores y verificación humana); desbalance (evaluar ponderación de la pérdida con datos de entrenamiento); generalización limitada a ambientes locales; alucinaciones (referencias y abstención); inyección de prompts (separar documentos e instrucciones y realizar pruebas); privacidad (datos autorizados y minimización). No se automatizarán decisiones coercitivas ni se publicarán credenciales.

## 8. Cómo ejecutar

El CP1 es documental. La implementación y las instrucciones reproducibles de SIAAR están pendientes. Se conservan a continuación los comandos de la plantilla como referencia para las próximas etapas; no constituyen una ejecución verificada del prototipo SIAAR.

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # Completar variables; nunca subir .env
python -m pytest
python app/app.py
```

## 9. Informe final (Final)

- Proyecto en Overleaf (enlace de lectura): pendiente.
- PDF final previsto: `docs/report/final-report.pdf`.

## 10. Créditos y licencias

| Recurso | Crédito / licencia |
|---|---|
| PANNs | Kong et al. (2020); código MIT; licencia específica de pesos pendiente de confirmación antes de redistribuir |
| UrbanSound8K | Salamon et al. (2014); CC BY-NC 3.0 |
| Qwen2.5-1.5B-Instruct | Qwen; Apache 2.0 según ficha preliminar |
| Embeddings MiniLM | Sentence Transformers; licencia por confirmar en la versión utilizada |
| FAISS y demás bibliotecas | Registrar versiones y licencias definitivas durante la implementación |
| Plantilla del curso | Repositorio proporcionado por el docente; conservar sus créditos y archivos de licencia |

Contribución actual del grupo: definición del problema, alcance, arquitectura propuesta y plan de adaptación y evaluación. El código, entrenamiento e integración aún están pendientes. El uso de licencias de terceros no queda sustituido por la licencia del repositorio.

Referencias complementarias: Salamon, J., Jacoby, C., & Bello, J. P. (2014). A dataset and taxonomy for urban sound research. https://doi.org/10.1145/2647868.2655045; Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. https://arxiv.org/abs/2005.11401.

## 11. Bitácora de entregas

| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | Pendiente | `cp1` (previsto) | Pendiente de registro; plazo original 04/12/2026 |
| CP2 | Pendiente | `cp2` (previsto) | 11/12/2026 (programada) |
| CP3 | Pendiente | `cp3` (previsto) | 25/12/2026 (programada) |
| CP4 | Pendiente | `cp4` (previsto) | 01/01/2027 (programada) |
| Final | Pendiente | `final` (previsto) | 09/01/2027 (programada) |

Presentaciones programadas: CP1 06/12/2026; CP2 13/12/2026; artículo 20/12/2026; CP3 27/12/2026; CP4 03/01/2027; final 09/01/2027. El integrante registrado asumirá las actividades de datos, entrenamiento, evaluación, RAG, interfaz y documentación mientras no se modifique la composición del grupo.
