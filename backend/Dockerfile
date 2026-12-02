# Backend = FastAPI app on top of the Intel DL Streamer image (provides gi/gstgva, OpenVINO, numpy, cv2).
# Pinned tag; digest of this tag when last verified (amd64 only):
#   sha256:0c7db4a0f014b03ca94f8feca7b23847b731c8eaebd5be7d3cc0c4bc237ed182
# Same digest as intel/dlstreamer:latest on 2026-10-28 (OpenVINO 2026.3.1, Python 3.12.3, Ubuntu 24.04).
FROM intel/dlstreamer:2026.3.0-20261027-weekly-ubuntu24

USER root
COPY requirements.docker.txt /tmp/requirements.docker.txt
# Ubuntu 24.04 pip is PEP 668 managed; this is a single-purpose image so installing system-wide is fine.
# numpy / opencv are intentionally absent from the requirements file: the image's own builds are used.
RUN python3 -m pip install --no-cache-dir --break-system-packages -r /tmp/requirements.docker.txt \
    && rm /tmp/requirements.docker.txt

# App code at /opt/backend. The pipeline (src/) is mounted at /app by compose and is never baked in.
COPY app /opt/backend/app
RUN chown -R 1000:1000 /opt/backend

# Do not set PYTHONPATH here: the base image's value carries the gi/gstgva paths. The backend adds
# PIPELINE_SRC_PATH to sys.path itself.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UPLOAD_DIR=/data/uploads

# Pre-create the upload dir so a fresh named volume inherits uid 1000 ownership.
RUN mkdir -p /data/uploads && chown -R 1000:1000 /data

USER 1000
WORKDIR /opt/backend
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=5 \
    CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
