# Sandbox image used to run AI-generated experiments.
# Build it with:  python scripts/build_sandbox_image.py
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Create an unprivileged user (uid/gid 1000). The code NEVER runs as root.
RUN groupadd --gid 1000 sandbox \
 && useradd --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin sandbox

# Install the scientific libraries the experiments are allowed to use.
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

# The host copies experiment.py into /workspace before starting the container.
RUN mkdir /workspace && chown sandbox:sandbox /workspace
WORKDIR /workspace

USER sandbox
CMD ["python", "-B", "/workspace/experiment.py"]
