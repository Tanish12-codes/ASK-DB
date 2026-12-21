# Container image for the Streamlit app. Hugging Face Spaces builds it with the
# Docker SDK (its built-in Streamlit SDK was retired); it also runs locally:
#   docker build -t askdb-app .
#   docker run --rm -p 8501:8501 --env-file .env askdb-app
#
# No secrets are baked in: API keys and DATABASE_URL arrive as environment
# variables (Space secrets on Hugging Face, --env-file locally).

FROM python:3.11-slim

# Spaces run containers as user 1000; owning /app avoids permission errors on write.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TRACE_DIR=/tmp/traces

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app askdb/ askdb/
COPY --chown=app:app app.py pyproject.toml ./
# Theme only; it must never set server.port (Spaces route only to 8501).
COPY --chown=app:app .streamlit/config.toml .streamlit/config.toml

USER app
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
# 8501 is the only port Spaces route to Streamlit (app_port in the Space README).
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
