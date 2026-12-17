# P3 · Semana 4 — Predictor Transformer causal

Autores: Xoel Sánchez Dacoba y Sebastián David Moreno Expósito.

El desarrollo, la prueba de causalidad, la comparativa frente a la LSTM de la Semana 3, la ablación sin acciones, los vídeos y las conclusiones están en `P3_Semana4_Transformer.ipynb` (entregado ya ejecutado de principio a fin). Este fichero resume los requisitos y cómo reproducirlo o reutilizar los modelos en la Semana 5.

## Contenido

| Fichero | Uso |
|---|---|
| `P3_Semana4_Transformer.ipynb` | Notebook de la Semana 4 (ejecutado, celdas 1–14 sin errores) |
| `transformer_layers.py` | Clases literales del Transformer causal del `Lab 12` (`Head`, `MultiHeadAttention`, `FeedForward`, `GPTBlock`) + `PositionalEmbedding` y `CUSTOM_OBJECTS` para cargar los `.keras` |
| `metric.py` | `visual_metrics` (score oficial, SSIM, gradiente y MSE) |
| `dataset.py`, `carracing48.py` | Módulos del entorno y generador de secuencias |
| `requirements.txt` | Dependencias del material de la práctica |
| `data/carracing_data.npz`, `data/latentes_train.npz`, `data/latentes_val.npz` | Partición fija (`seed=1488` train, `seed=1314` val) y latentes precalculados |
| `models/encoder_elegido.keras`, `models/decoder_elegido.keras`, `models/eleccion.json` | Autoencoder congelado de la Semana 2 (`Plano Semana 1 d=128`) |
| `models/predictor_lstm_elegido.keras`, `models/config_semana3.json` | Referencia LSTM de la Semana 3 (`LSTM 6 pasos`) para comparación directa |
| `models/predictor_transformer_elegido.keras` | Predictor Transformer causal de un paso (`2×2` cabezas de 64 + atajo de acción, 439 001 params) (generado) |
| `models/predictor_transformer_noact.keras` | Variante de ablación sin acciones (430 592 params) (generado) |
| `models/config_semana4.json` | Configuración, parámetros, tiempos y métricas por horizonte para la Semana 5 (generado) |
| `videos/comparativa_{acierto,mediano,fallo}.gif` | Vídeos animados a 12 fps (Realidad, LSTM S3, Transformer con acciones, Transformer sin acciones y mapa de error) (generados) |

## Reproducir

1. Activa el entorno con TensorFlow 2.x y Keras 3 e instala las dependencias si faltan:
   ```
   pip install -r requirements.txt
   ```
2. Ejecuta `P3_Semana4_Transformer.ipynb` de principio a fin desde esta carpeta (los datos y modelos base ya están incluidos en `data/` y `models/`):
   ```
   jupyter nbconvert --to notebook --execute P3_Semana4_Transformer.ipynb
   ```
3. Semilla global `77` y operaciones deterministas activadas.

## Interfaz del predictor para la Semana 5

```python
import keras
import transformer_layers as tl  # clases literales del Lab 12

encoder   = keras.models.load_model('models/encoder_elegido.keras', compile=False)
predictor = keras.models.load_model('models/predictor_transformer_elegido.keras', compile=False, custom_objects=tl.CUSTOM_OBJECTS)
decoder   = keras.models.load_model('models/decoder_elegido.keras', compile=False)
```

El predictor acepta `[latents (B,12,128), hist_actions (B,11), curr_action (B,)] -> (B,128)` con acciones enteras en `{0, 1, 2, 3, 4}` (`int32`/`int64`), conservando exactamente la misma firma de un paso que la LSTM de la Semana 3.
