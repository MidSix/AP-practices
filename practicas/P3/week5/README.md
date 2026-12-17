# P3 · Semana 5 — Entorno real frente al modelo y competición (Kaggle)

Autores: Xoel Sánchez Dacoba y Sebastián David Moreno Expósito.

## Contenido

| Fichero | Uso |
|---|---|
| `P3_Semana5_JuegoYCompeticion.ipynb` | Notebook principal de la Semana 5 (conjunta vs. secuencial, pruebas de integración, partida 48 pasos, Kaggle y conclusiones) |
| `interactive_alumno.py` | Clase `ComparisonSession` completada (`_initialize_latents`, `_predict_next`, `_advance_history`) |
| `comparador.ipynb` | Interfaz interactiva con `WASD` apuntando a los modelos de `models/` |
| `transformer_layers.py` | Capas literales del Lab 12 (`CUSTOM_OBJECTS`) necesarias para recargar los `.keras` |
| `metric.py`, `submission.py`, `carracing48.py`, `dataset.py` | Módulos oficiales de evaluación, exportación Kaggle y entorno |
| `requirements.txt`, `requirements-interactive.txt`, `INTERACTIVO.md` | Dependencias e instrucciones del comparador |
| `test_inputs.npz`, `sample_submission.csv` | Entradas reservadas de Kaggle y ejemplo de envío |
| `models/encoder_elegido.keras`, `models/decoder_elegido.keras` | Autoencoder congelado de la Semana 2 (`Plano Semana 1 d=128`) |
| `models/predictor_transformer_elegido.keras` | Predictor secuencial de un paso (Semana 4, `2×2 + action skip`, 439 001 params) |
| `models/predictor_conjunto.keras` | Predictor de salida conjunta causal de 24 pasos (441 945 params) (generado) |
| `models/config_semana5.json` | Métricas de validación, tiempos y estrategia elegida para Kaggle (generado) |
| `videos/comparativa_s5_{acierto,mediano,fallo}.gif`, `videos/partida_48_pasos.gif` | Vídeos comparativos y partida grabada (generados) |
| `submission.csv` | Envío final de Kaggle generado sobre `test_inputs.npz` (generado) |

## Reproducir sin reentrenar (Kaggle)

En la Sección 7 de `P3_Semana5_JuegoYCompeticion.ipynb`, la función `predict_kaggle_from_disk(context_u8, actions_35)` carga los `.keras` desde disco con `transformer_layers.CUSTOM_OBJECTS` y genera `(N, 24, 48, 48, 3)` en `[0, 1]` sin reentrenar.
