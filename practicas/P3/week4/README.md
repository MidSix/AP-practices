# P3 · Semana 4 — Predictor Transformer causal

Autores: Xoel Sánchez Dacoba y Sebastián David Moreno Expósito.

El desarrollo, la prueba de causalidad, la comparativa frente a la LSTM de la Semana 3, la ablación sin acciones, los vídeos y las conclusiones están en `P3_Semana4_Transformer.ipynb`. Este fichero resume los requisitos y cómo reproducirlo o reutilizar los modelos en la Semana 5.

## Contenido

| Fichero | Uso |
|---|---|
| `P3_Semana4_Transformer.ipynb` | Notebook de la Semana 4 |
| `transformer_layers.py` | Capas del Transformer causal estilo GPT-2 (`Lab 12`: `Head`, `MultiHeadAttention`, `FeedForward`, `GPTBlock`, `PositionalEmbedding`) juntas en el diccionario `CUSTOM_OBJECTS`, que se pasa a `load_model` con `custom_objects` para poder cargar los `.keras` |
| `metric.py` | `visual_metrics` (score oficial, SSIM, gradiente y MSE) |
| `dataset.py`, `carracing48.py` | Módulos del entorno y generador de secuencias |
| `requirements.txt` | Dependencias del material de la práctica |
| `models/encoder_elegido.keras`, `models/decoder_elegido.keras`, `models/eleccion.json` | Autoencoder congelado de la Semana 2 (`Plano Semana 1 d=128`) |
| `models/predictor_lstm_elegido.keras`, `models/config_semana3.json` | Referencia LSTM de la Semana 3 (`LSTM 6 pasos`) para comparación directa |
| `models/predictor_transformer_elegido.keras` | Predictor Transformer causal de un paso con acciones (generado) |
| `models/predictor_transformer_noact.keras` | Variante de ablación sin acciones (generado) |
| `models/config_semana4.json` | Configuración, parámetros, tiempos y métricas por horizonte para la Semana 5 (generado) |
| `videos/comparativa_{acierto,mediano,fallo}.gif` | Vídeos animados a 12 fps (Realidad, LSTM S3, Transformer con acciones, Transformer sin acciones y mapa de error) (generados) |

## Reproducir

1. Activa el entorno con TensorFlow 2.x y Keras 3 e instala las dependencias si faltan:
   ```
   pip install -r requirements.txt
   ```
2. Asegúrate de que `week4/data/` contiene `carracing_data.npz`, `latentes_train.npz` y `latentes_val.npz`. El notebook solo busca dentro de `week4/` y da error si falta alguno.
3. Abre y ejecuta `P3_Semana4_Transformer.ipynb` de principio a fin:
   ```
   jupyter nbconvert --to notebook --execute P3_Semana4_Transformer.ipynb
   ```
4. Semilla global `77` y operaciones deterministas activadas.

## Interfaz del predictor para la Semana 5

```python
import keras
import transformer_layers as tl  # clases literales del Lab 12

encoder   = keras.models.load_model('models/encoder_elegido.keras', compile=False)
predictor = keras.models.load_model('models/predictor_transformer_elegido.keras', compile=False, custom_objects=tl.CUSTOM_OBJECTS)
decoder   = keras.models.load_model('models/decoder_elegido.keras', compile=False)
```

El predictor acepta acciones enteras en `{0, 1, 2, 3, 4}` (`int32`/`int64`) y conserva exactamente la misma firma de un paso que la LSTM de la Semana 3.
