FROM python:3.12-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    git-lfs \
    ca-certificates \
    wget \
    unzip \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN git lfs install --system

COPY train_requirements.txt .
RUN python -m pip install --no-cache-dir -r train_requirements.txt

COPY . .

CMD ["bash"]