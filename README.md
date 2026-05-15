# Practica 2 — Repo 2 (API REST con FastAPI)

API REST local que sirve el modelo entrenado en el Repo 1. Encadena los tres artefactos fitteados y aplica la politica de derivacion del enunciado:

```
df_raw (JSON)  ->  preprocessor.transform  ->  filter.transform
              ->  practica2_model.predict_with_decision
              ->  { p_default, p_low, p_high, decision, reason }
```

Regla de derivacion: `decision = "agent"` si `p_high - p_low > 0.2`, en caso contrario `decision = "auto"`.

## Estructura

```
.
├── api/
│   └── main.py                          # Aplicacion FastAPI (endpoints + carga de artefactos)
├── src/                                 # Necesario para que pickle deserialice los .pkl
│   ├── preprocessing/base_preprocessing.py
│   ├── filtering/base_filtering.py
│   └── model/practica2_model.py
├── artifacts/
│   ├── preprocessor.pkl                 # heredado de Practica 1
│   ├── filter.pkl                       # heredado de Practica 1
│   └── practica2_model.pkl              # generado por el Repo 1 (debes copiarlo aqui)
├── examples/
│   └── payload_example.json             # JSON de ejemplo para POST /predict
├── pyproject.toml
└── README.md
```

## Como ejecutar en local

Requiere [uv](https://docs.astral.sh/uv/) (mismo gestor que el repo de clase).

```bash
# 1) Crear el entorno
uv sync

# 2) Copiar el modelo generado por el Repo 1 a la carpeta artifacts/
cp /ruta/al/Repo1/artifacts/practica2_model.pkl artifacts/

# 3) Arrancar la API
uv run uvicorn api.main:app --reload --port 8080
```

La API estara disponible en:
- **Swagger UI**: http://localhost:8080/docs
- **Health check**: http://localhost:8080/health

## Endpoints

### `GET /health`

Comprueba que los tres artefactos estan cargados.

```bash
curl http://localhost:8080/health
```

Respuesta:
```json
{
  "status": "ok",
  "preprocessor_loaded": true,
  "filter_loaded": true,
  "model_loaded": true,
  "model_version": "1.0.0",
  "model_uploaded_at": "2026-05-15T12:34:56+00:00"
}
```

### `POST /model/upload`

Sube un nuevo `.pkl` del modelo (multipart/form-data) y lo deja activo en memoria.

```bash
curl -X POST http://localhost:8080/model/upload \
     -F "file=@artifacts/practica2_model.pkl"
```

Respuesta:
```json
{
  "status": "loaded",
  "version": "1.0.0",
  "uploaded_at": "2026-05-15T12:34:56+00:00",
  "model_name": "catboost_unbalanced"
}
```

### `POST /predict`

Recibe un JSON con las features crudas del cliente (mismas columnas que `data/variables_withExperts.xlsx`, sin preprocesar) y devuelve la prediccion completa.

```bash
curl -X POST http://localhost:8080/predict \
     -H "Content-Type: application/json" \
     -d @examples/payload_example.json
```

Respuesta:
```json
{
  "p_default": 0.31,
  "p_low": 0.22,
  "p_high": 0.41,
  "decision": "agent",
  "reason": "p_high - p_low > 0.2"
}
```

## Que se carga al arrancar

Cuando lanzas `uvicorn api.main:app`, la API ejecuta su `on_event("startup")`:

1. Carga `artifacts/preprocessor.pkl` y `artifacts/filter.pkl` (artefactos heredados de Practica 1; no cambian).
2. Si existe `artifacts/practica2_model.pkl`, lo carga como modelo activo.
3. Si NO existe, la API arranca igual pero `/predict` devuelve 503 hasta que subas uno via `/model/upload`.

## Politica de derivacion

La regla esta en `api/main.py`:

```python
WIDTH_THRESHOLD = 0.2  # politica de derivacion (enunciado)
...
decision = "agent" if (p_high - p_low) > WIDTH_THRESHOLD else "auto"
```

Esto se aplica dentro de `practica2_model.predict_with_decision()`, que devuelve directamente el dict completo.

## Validacion del modelo subido

Al subir un nuevo `.pkl` por `/model/upload`, la API valida que el objeto deserializado expone los metodos esperados: `predict_proba`, `predict_interval` y `predict_with_decision`. Si falta alguno, devuelve 400 con el detalle.

## Logging

Las trazas van a stdout (formato `[INFO] api: ...`). En produccion se podria capturar a fichero o agregar a un sidecar. **Por seguridad NO se loguea el payload completo de `/predict`** (puede contener datos personales).

## Tests rapidos

Una vez levantada la API, hay un script de ejemplo con curl:

```bash
# health
curl -s http://localhost:8080/health | jq

# upload (sube un .pkl)
curl -s -X POST http://localhost:8080/model/upload -F "file=@artifacts/practica2_model.pkl" | jq

# predict
curl -s -X POST http://localhost:8080/predict \
     -H "Content-Type: application/json" \
     -d @examples/payload_example.json | jq
```

## Solucion de problemas

- **`503 No hay modelo cargado`**: copia `practica2_model.pkl` a `artifacts/` o usa `/model/upload`.
- **`422 Error en preprocesado`**: el payload no contiene todas las columnas crudas esperadas. Mira `examples/payload_example.json` o consulta `data/variables_withExperts.xlsx` del Repo 1 para la lista completa.
- **Error de pickle al arrancar**: revisa que las versiones de `pandas`, `scikit-learn`, etc., son las del `pyproject.toml`. Los `.pkl` se generaron con `pandas>=2.3` y `scikit-learn>=1.8`.

## Stack

- **FastAPI** + **uvicorn**: framework web + servidor ASGI.
- **python-multipart**: necesario para el upload de ficheros.
- **pydantic v2**: validacion de payloads y respuestas.
- Todas las librerias del Repo 1 (para deserializar los .pkl): scikit-learn, lightgbm, catboost, venn-abers, skrub, sentence-transformers, feature-engine.

## Reproducibilidad

`uv.lock` (generado por `uv sync`) fija versiones exactas. `random_state=42` no aplica aqui (la API solo inferencia). Para reproducir el flujo completo: clonar este repo, `uv sync`, copiar el `.pkl` del Repo 1, `uv run uvicorn api.main:app --port 8080`.
