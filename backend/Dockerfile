# Backend on top of Intel DL Streamer (GStreamer + gstgva + OpenVINO come from the base image).
# `latest` matches what the teammates tested; pin a concrete tag after the first successful run.
ARG DLSTREAMER_TAG=latest
FROM intel/dlstreamer:${DLSTREAMER_TAG}

# Root is needed to read /dev/dri and /dev/accel when they are passed through (see compose.yaml).
USER root
WORKDIR /backend

# --system-site-packages keeps the base image's gi / gstgva / openvino visible next to the pinned requirements.
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY app ./app
COPY tests ./tests
COPY pytest.ini ./

# Videos and ./src (teammates' detector code, configs, models) are mounted at run time, never baked into the image.
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
