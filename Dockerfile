# 畢業規定 RAG：同一個 image 跑兩個服務（見 docker-compose.yml）
#   api：FastAPI，檢索 + 生成（啟動指令在 compose 的 command 指定）
#   app：Streamlit 介面，只呼叫 api（預設指令）
# LLM 由外部 Ollama 提供
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    OLLAMA_URL=http://ollama:11434

WORKDIR /app

# 先裝 CPU 版 torch（預設的 CUDA 版多好幾 GB），再裝其餘套件；requirements 不變就吃 cache
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY src/ src/
COPY data/ data/
COPY app.py .
COPY .streamlit/ .streamlit/

# 建置時就下載 bge-m3 並建好 Chroma + BM25 索引，容器啟動不用再等。
# 只抓 sentence-transformers 需要的檔案（略過 onnx/、colbert 等）；之後離線建索引，
# 否則 transformers 會再從 HF 自動轉檔分支抓一份 model.safetensors（多 2.2GB）
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('BAAI/bge-m3', allow_patterns=['*.json', '*.model', 'pytorch_model.bin', '1_Pooling/*'])"
ENV HF_HUB_OFFLINE=1
RUN python -m src.index

EXPOSE 8000 8501
# 這個 HEALTHCHECK 給 app；api 服務在 docker-compose.yml 裡用自己的 healthcheck 覆蓋
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# config.toml 綁 localhost 是為了本機安全；容器內要綁 0.0.0.0，對外開放與否由 -p 決定
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
