# Bonus opcional: imagen Docker reproducible para arrancar la API
FROM python:3.12-slim

WORKDIR /app

# Instalar uv
RUN pip install --no-cache-dir uv

# Copiar pyproject y resolver dependencias
COPY pyproject.toml ./
RUN uv pip install --system --no-cache .

# Copiar el codigo
COPY api/ ./api/
COPY src/ ./src/
COPY artifacts/ ./artifacts/

EXPOSE 8080

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
