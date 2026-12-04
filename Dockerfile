FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Strictly pinned dependency installation for total build reproducibility
COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock

# Copy modular codebase and automated test/eval suite
COPY src/ ./src/
COPY tests/ ./tests/

# Train and serialize Tier 2 offline semantic model at image build time (zero runtime network dependency)
RUN python -m src.cli train \
    && addgroup --system appgroup \
    && adduser --system --ingroup appgroup --no-create-home appuser \
    && chown -R appuser:appgroup /app

USER appuser

# One-command execution: unit/invariant tests, 600-call OOD adversarial eval, and 20k-call scale benchmark (<3m total)
CMD ["sh", "-c", "pytest -v -o cache_dir=/tmp/pytest_cache && python tests/eval_adversarial.py && python -m src.cli bench --calls 20000 --chunk-size 2000"]
