FROM python:3.12-slim

# Keep bytecode out of read-only mounted workspaces and flush test output immediately.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace

RUN pip install --no-cache-dir pytest

# Run untrusted generated code and tests as an unprivileged user.
RUN useradd --create-home --shell /bin/bash sandbox
USER sandbox
WORKDIR /workspace
