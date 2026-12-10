# P3 · Semana 3 — Ventanas temporales y predictor recurrente (LSTM)

Autores: Xoel Sánchez Dacoba y Sebastián David Moreno Expósito.

El desarrollo, los experimentos (1 paso frente a varios pasos), las curvas por horizonte, los vídeos y las conclusiones están en `P3_Semana3_PredictorRecurrente.ipynb`. Este fichero resume los requisitos y cómo reproducirlo o reutilizar los modelos en las Semanas 4 y 5.

## Contenido

| Fichero | Uso |
|---|---|
| `P3_Semana3_PredictorRecurrente.ipynb` | Notebook de la Semana 3 |
| `metric.py` | `visual_metrics` (score oficial, SSIM, gradiente y MSE) |
| `dataset.py`, `carracing48.py` | Módulos del entorno y generador de secuencias |
| `requirements.txt` | Dependencias del material de la práctica |
| `models/encoder_elegido.keras`, `models/decoder_elegido.keras`, `models/eleccion.json` | Autoencoder elegido y congelado en la Semana 2 (`Plano Semana 1 d=128`; copia local incluida en esta carpeta, idéntica a la de la Semana 2: el notebook la carga desde `models/`, directorio que forma parte del .zip entregado) |
| `models/predictor_lstm_1step.keras` | Predictor LSTM de 1 paso entrenado con *teacher forcing* ($K=1$) (generado) |
| `models/predictor_lstm_multistep.keras` | Predictor LSTM de 1 paso entrenado de forma autorregresiva ($K=6$) (generado) |
| `models/predictor_lstm_elegido.keras` | Mejor predictor LSTM según `Score` en validación (horizontes 1–24) (generado) |
| `models/config_semana3.json` | Capas perceptuales, hiperparámetros y métricas por horizonte para comparar en Semana 4 (generado) |
| `videos/comparativa_{acierto,curva,fallo}.gif` | Vídeos animados a 12 fps (Realidad, Baseline, LSTM 1 paso, LSTM varios pasos y mapa de error) (generados) |

## Reproducir

1. Activa el entorno con TensorFlow 2.x y Keras 3 e instala las dependencias si faltan:
   ```
   pip install -r requirements.txt
   ```
2. La carpeta es autosuficiente: `data/` (secuencias y latentes) y `models/` (autoencoder congelado) ya están incluidos.
3. Abre y ejecuta `P3_Semana3_PredictorRecurrente.ipynb` de principio a fin:
   ```
   jupyter nbconvert --to notebook --execute P3_Semana3_PredictorRecurrente.ipynb
   ```
4. Semilla global `77` y operaciones deterministas activadas. Con GPU (p. ej. RTX 2060), la ejecución completa (25 épocas para 1 paso + 25 épocas para 6 pasos + evaluación 1–24 + vídeos) tarda aproximadamente 5–7 minutos. Si la GPU tiene poca VRAM, reduce `BATCH_SIZE` de `64` a `32` en la sección 6.1.

## Interfaz del predictor para las Semanas 4 y 5

```python
import keras, numpy as np

encoder   = keras.models.load_model('models/encoder_elegido.keras', compile=False)       # (B, 48, 48, 3) -> (B, 128)
predictor = keras.models.load_model('models/predictor_lstm_elegido.keras', compile=False) # [(B,12,128), (B,11), (B,)] -> (B, 128)
decoder   = keras.models.load_model('models/decoder_elegido.keras', compile=False)       # (B, 128) -> (B, 48, 48, 3) en [0, 1]
```

El predictor utiliza `stateful=False`, acepta acciones enteras en `{0, 1, 2, 3, 4}` (`int32`/`int64`) y no requiere `custom_objects`.
