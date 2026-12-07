# Image chạy pipeline trên máy chủ GPU NVIDIA (cần NVIDIA Container Toolkit).
#   docker build -t qwen3-asr-vi .
#   docker run --gpus all --shm-size 8g -e HF_TOKEN -e RUN=v3 \
#       -v "$PWD/data:/workspace/qwen3-asr-vi/data" -v "$PWD/exp:/workspace/qwen3-asr-vi/exp" \
#       -v hf-cache:/cache/huggingface qwen3-asr-vi
# Mặc định chạy scripts/run_pipeline.sh (dữ liệu -> train -> đánh giá); đổi lệnh: thêm "bash" hoặc
# "python scripts/evaluate_wer.py ..." sau tên image.
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HOME=/cache/huggingface \
    INSTALL=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/qwen3-asr-vi
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY scripts ./scripts
COPY build_colab_notebook.py README.md LICENSE ./

ENTRYPOINT ["bash", "-c", "if [ $# -gt 0 ]; then exec \"$@\"; else exec bash scripts/run_pipeline.sh; fi", "--"]
