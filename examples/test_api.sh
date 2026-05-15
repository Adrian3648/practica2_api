#!/usr/bin/env bash
# Script de prueba de la API local.
# Asume que la API esta levantada en http://localhost:8080
# (lanzarla previamente con: uv run uvicorn api.main:app --reload --port 8080)

set -e

BASE_URL="${BASE_URL:-http://localhost:8080}"

echo "===================================================="
echo "1) Health check"
echo "===================================================="
curl -s "$BASE_URL/health"
echo ""
echo ""

echo "===================================================="
echo "2) Upload del modelo"
echo "===================================================="
curl -s -X POST "$BASE_URL/model/upload" \
     -F "file=@artifacts/practica2_model.pkl"
echo ""
echo ""

echo "===================================================="
echo "3) Predict con un payload de ejemplo"
echo "===================================================="
curl -s -X POST "$BASE_URL/predict" \
     -H "Content-Type: application/json" \
     -d @examples/payload_example.json
echo ""
echo ""

echo "===================================================="
echo "Listo. Para mas pruebas: $BASE_URL/docs (Swagger UI)"
echo "===================================================="
