FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim AS runner

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/home/appuser/.local/bin:${PATH}"

WORKDIR /app
COPY --from=builder /install /usr/local
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/chroma_db \
    && chown -R appuser:appuser /app
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser data ./data
COPY --chown=appuser:appuser scripts ./scripts

# 复用宿主已下载的嵌入模型缓存（约 460MB），避免构建时重新联网下载
COPY --chown=appuser:appuser .hf_cache /app/.hf_cache

USER appuser
ENV HF_HOME=/app/.hf_cache

# 构建期用本地缓存生成 Chroma + BM25 索引，使镜像开箱可用
RUN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/rebuild_index.py

# 模型与索引已固化在镜像内，运行时禁止联网校验
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
