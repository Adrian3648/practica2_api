"""Wrapper picklable del modelo final de la Practica 2.

Encapsula un VennAbersCalibrator y expone una API limpia:
- predict_proba(X)        -> probabilidad puntual calibrada
- predict_interval(X)     -> (p_low, p_high) por muestra
- predict_with_decision(X, width_threshold=0.2)
                          -> dict con p_default, p_low, p_high, decision, reason

El objeto interno `va_cal` ya contiene el modelo base entrenado
(LightGBM o CatBoost) en `va_cal.estimator`, asi que persistir este
wrapper persiste todo lo necesario.
"""
from __future__ import annotations
from datetime import datetime
import numpy as np


class Practica2Model:
    VERSION = '1.0.0'

    def __init__(self, va_cal, model_name: str, metadata: dict | None = None):
        self.va_cal = va_cal
        self.model_name = model_name
        self.metadata = metadata or {}
        self.metadata.setdefault('created_at', datetime.utcnow().isoformat() + 'Z')
        self.metadata.setdefault('version', self.VERSION)

    def predict_proba(self, X):
        return self.va_cal.predict_proba(X)[:, 1]

    def predict_interval(self, X):
        _, p0p1 = self.va_cal.predict_proba(X, p0_p1_output=True)
        p0p1 = np.asarray(p0p1)
        if p0p1.ndim == 3:
            p_low = p0p1[:, :, 0].mean(axis=0)
            p_high = p0p1[:, :, 1].mean(axis=0)
        else:
            p_low = p0p1[:, 0]
            p_high = p0p1[:, 1]
        return p_low, p_high

    def predict_with_decision(self, X, width_threshold: float = 0.2):
        p = self.predict_proba(X)
        p_low, p_high = self.predict_interval(X)
        width = p_high - p_low
        is_agent = width > width_threshold
        return {
            'p_default': p,
            'p_low'    : p_low,
            'p_high'   : p_high,
            'decision' : np.where(is_agent, 'agent', 'auto'),
            'reason'   : np.where(
                is_agent,
                f'p_high - p_low > {width_threshold}',
                f'p_high - p_low <= {width_threshold}',
            ),
        }
