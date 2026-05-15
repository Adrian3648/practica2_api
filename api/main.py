"""
API REST de la Practica 2.

Encadena tres artefactos fitteados:
  1. preprocessor.pkl  (heredado de Practica 1)  -> preprocessor.transform(df_raw)
  2. filter.pkl        (heredado de Practica 1)  -> filter.transform(df_pre)
  3. practica2_model.pkl (generado en Repo 1)    -> predict_proba + intervalo Venn-Abers

Endpoints:
  - POST /model/upload : sube un nuevo .pkl del modelo, lo valida y lo deja activo
  - POST /predict      : recibe JSON con features crudas y devuelve
                         {p_default, p_low, p_high, decision, reason}

Arranque local:
  uv run uvicorn api.main:app --reload --port 8080
"""
from __future__ import annotations

import io
import os
import pickle
import sys
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Asegurar que src/ es importable (para deserializar los pickles)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Importar las clases necesarias para que `pickle.load` pueda reconstruir los objetos
from src.preprocessing.base_preprocessing import BasePreprocess  # noqa: F401
from src.filtering.base_filtering import BaseFiltering  # noqa: F401
from src.model.practica2_model import Practica2Model  # noqa: F401


# =============================================================================
# Configuracion
# =============================================================================
ARTIFACTS_DIR = ROOT / "artifacts"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.pkl"
FILTER_PATH = ARTIFACTS_DIR / "filter.pkl"
MODEL_PATH = ARTIFACTS_DIR / "practica2_model.pkl"

WIDTH_THRESHOLD = 0.2  # politica de derivacion (enunciado)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("api")


# =============================================================================
# Estado en memoria (singleton)
# =============================================================================
class ModelState:
    """Contenedor singleton para los tres artefactos cargados en memoria."""

    def __init__(self) -> None:
        self.preprocessor: Any | None = None
        self.feature_filter: Any | None = None
        self.model: Practica2Model | None = None
        self.model_version: str | None = None
        self.model_uploaded_at: str | None = None

    def load_static(self) -> None:
        """Carga preprocessor y filter (heredados, no cambian entre uploads)."""
        log.info("Cargando preprocessor.pkl ...")
        with open(PREPROCESSOR_PATH, "rb") as f:
            self.preprocessor = pickle.load(f)
        log.info("preprocessor.pkl cargado: %s", type(self.preprocessor).__name__)

        log.info("Cargando filter.pkl ...")
        with open(FILTER_PATH, "rb") as f:
            self.feature_filter = pickle.load(f)
        log.info(
            "filter.pkl cargado: %s | n_features_final=%s",
            type(self.feature_filter).__name__,
            getattr(self.feature_filter, "n_features_final", "?"),
        )

    def load_model_from_path(self, path: Path) -> None:
        """Carga el modelo desde una ruta local."""
        with open(path, "rb") as f:
            model_obj = pickle.load(f)
        self._activate_model(model_obj)

    def load_model_from_bytes(self, raw: bytes) -> None:
        """Carga el modelo desde un buffer de bytes (multipart upload)."""
        model_obj = pickle.loads(raw)
        self._activate_model(model_obj)

    def _activate_model(self, model_obj: Any) -> None:
        # Validar que tiene los metodos esperados
        required = ("predict_proba", "predict_interval", "predict_with_decision")
        missing = [m for m in required if not hasattr(model_obj, m)]
        if missing:
            raise ValueError(
                f"El modelo subido no expone los metodos requeridos: {missing}. "
                f"Esperado: una instancia compatible con Practica2Model."
            )
        self.model = model_obj
        self.model_version = getattr(model_obj, "metadata", {}).get("version", "unknown")
        self.model_uploaded_at = datetime.now(timezone.utc).isoformat()
        log.info(
            "Modelo activado: %s (version=%s)",
            getattr(model_obj, "model_name", type(model_obj).__name__),
            self.model_version,
        )


state = ModelState()


# =============================================================================
# Esquemas Pydantic
# =============================================================================
class PredictResponse(BaseModel):
    p_default: float = Field(..., description="Probabilidad puntual calibrada de impago.")
    p_low: float = Field(..., description="Limite inferior del intervalo Venn-Abers.")
    p_high: float = Field(..., description="Limite superior del intervalo Venn-Abers.")
    decision: str = Field(..., description='"auto" si el modelo decide, "agent" si se deriva a humano.')
    reason: str = Field(..., description="Justificacion textual de la decision.")


class UploadResponse(BaseModel):
    status: str
    version: str | None
    uploaded_at: str | None
    model_name: str | None = None


class HealthResponse(BaseModel):
    status: str
    preprocessor_loaded: bool
    filter_loaded: bool
    model_loaded: bool
    model_version: str | None
    model_uploaded_at: str | None


# =============================================================================
# Aplicacion FastAPI
# =============================================================================
app = FastAPI(
    title="Practica 2 - API de scoring de impago",
    description=(
        "Sirve probabilidades de impago calibradas con Venn-Abers "
        "e incluye una politica de derivacion a agente humano cuando "
        "la incertidumbre (p_high - p_low) supera 0.2."
    ),
    version="1.0.0",
)


@app.on_event("startup")
def _startup() -> None:
    """Al arrancar la API: cargamos los pickles estaticos y, si existe, el modelo por defecto."""
    log.info("Iniciando API. ROOT=%s", ROOT)
    if not PREPROCESSOR_PATH.exists() or not FILTER_PATH.exists():
        log.error(
            "Faltan artefactos estaticos. Se esperan en %s y %s.",
            PREPROCESSOR_PATH, FILTER_PATH,
        )
        raise RuntimeError("Faltan preprocessor.pkl o filter.pkl en artifacts/")
    state.load_static()

    if MODEL_PATH.exists():
        log.info("Cargando modelo por defecto desde %s ...", MODEL_PATH)
        state.load_model_from_path(MODEL_PATH)
    else:
        log.warning(
            "No hay modelo por defecto en %s. Use POST /model/upload para cargar uno.",
            MODEL_PATH,
        )


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {
        "service": "Practica 2 - API de scoring de impago",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if state.model is not None else "no_model_loaded",
        preprocessor_loaded=state.preprocessor is not None,
        filter_loaded=state.feature_filter is not None,
        model_loaded=state.model is not None,
        model_version=state.model_version,
        model_uploaded_at=state.model_uploaded_at,
    )


# -----------------------------------------------------------------------------
# POST /model/upload
# -----------------------------------------------------------------------------
@app.post(
    "/model/upload",
    response_model=UploadResponse,
    summary="Sube un nuevo artefacto del modelo y lo activa en memoria.",
)
async def upload_model(file: UploadFile = File(...)) -> UploadResponse:
    """Acepta un .pkl como multipart/form-data, lo valida y lo deja activo.

    Devuelve la version del modelo y un timestamp de carga.
    """
    if not file.filename or not file.filename.endswith(".pkl"):
        raise HTTPException(
            status_code=400,
            detail="Se esperaba un fichero .pkl (multipart/form-data).",
        )

    raw = await file.read()
    log.info("Recibido %s (%.1f KB)", file.filename, len(raw) / 1024)

    # Guardar copia en disco para persistencia
    backup_path = ARTIFACTS_DIR / f"uploaded_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{file.filename}"
    try:
        with open(backup_path, "wb") as f:
            f.write(raw)
    except OSError as e:
        log.warning("No se pudo guardar copia: %s", e)

    try:
        state.load_model_from_bytes(raw)
    except Exception as e:
        log.exception("Error cargando el modelo subido")
        raise HTTPException(status_code=400, detail=f"Modelo invalido: {e}")

    return UploadResponse(
        status="loaded",
        version=state.model_version,
        uploaded_at=state.model_uploaded_at,
        model_name=getattr(state.model, "model_name", None),
    )


# -----------------------------------------------------------------------------
# POST /predict
# -----------------------------------------------------------------------------
@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Devuelve probabilidad de impago + intervalo + decision.",
)
async def predict(payload: dict[str, Any]) -> PredictResponse:
    """Recibe un JSON con las features crudas del cliente y devuelve:

    - `p_default`: probabilidad puntual calibrada de impago.
    - `p_low`, `p_high`: intervalo de probabilidad Venn-Abers.
    - `decision`: "agent" si `p_high - p_low > 0.2`, en caso contrario "auto".
    - `reason`: justificacion textual.

    El payload debe ser un objeto con las mismas columnas que
    `data/variables_withExperts.xlsx`, sin preprocesar.
    """
    if state.model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No hay modelo cargado en memoria. "
                "Suba uno con POST /model/upload o coloque practica2_model.pkl en artifacts/."
            ),
        )

    # Construir DataFrame de una fila a partir del payload
    try:
        df_raw = pd.DataFrame([payload])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Payload no convertible a DataFrame: {e}")

    # Pipeline: preprocesado -> filtrado -> modelo
    try:
        df_pre, _ = state.preprocessor.transform(df_raw)
    except Exception as e:
        log.exception("Error en preprocessor.transform")
        raise HTTPException(status_code=422, detail=f"Error en preprocesado: {e}")

    try:
        df_filt = state.feature_filter.transform(df_pre)
    except Exception as e:
        log.exception("Error en filter.transform")
        raise HTTPException(status_code=422, detail=f"Error en filtrado: {e}")

    try:
        out = state.model.predict_with_decision(df_filt, width_threshold=WIDTH_THRESHOLD)
    except Exception as e:
        log.exception("Error en model.predict_with_decision")
        raise HTTPException(status_code=500, detail=f"Error en inferencia: {e}")

    # Extraer escalar (predecimos UNA fila)
    p_default = float(np.asarray(out["p_default"]).ravel()[0])
    p_low     = float(np.asarray(out["p_low"]).ravel()[0])
    p_high    = float(np.asarray(out["p_high"]).ravel()[0])
    decision  = str(np.asarray(out["decision"]).ravel()[0])
    reason    = str(np.asarray(out["reason"]).ravel()[0])

    return PredictResponse(
        p_default=p_default,
        p_low=p_low,
        p_high=p_high,
        decision=decision,
        reason=reason,
    )
