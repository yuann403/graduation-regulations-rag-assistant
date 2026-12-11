"""HTTP 服務層：把「檢索 + 生成」包成 API，網頁、MCP、其他程式都打同一組端點。

用法:
    uvicorn src.api:app --port 8000          # 互動式文件：http://localhost:8000/docs

端點:
    POST /query    完整流程（抽學年度 → 可能反問 → 檢索 → 本機 LLM 生成），等同 pipeline.answer()
    POST /search   只檢索、不生成，回傳合併後的條文與出處；給 MCP / agent 當 tool，由呼叫端的 LLM 組答案
    GET  /health   檢索模型是否載入、LLM 是否可用

設計:
    - 無狀態。「反問學年度後，使用者只回一個年份」的多輪邏輯留在 client（網頁的 session_state），
      API 每次都是完整的一問一答，任何 client 都能直接用。
    - 模型在啟動時載入一次（lifespan），之後常駐記憶體。
    - 端點用一般 def 而不是 async def：檢索（torch、Chroma）與呼叫 Ollama 都是阻塞操作，
      FastAPI 會把 def 端點丟到 threadpool 執行，不會卡住 event loop。
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import pipeline
from src.config import GEN_TOP_K, LLM_PROVIDER, OLLAMA_MODEL, OLLAMA_URL

Program = Literal["碩士班", "碩專班"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    pipeline.get_retriever()            # 預先載入 bge-m3、Chroma、BM25（約 10 秒）
    yield


app = FastAPI(title="中興資管碩士班 畢業規定 RAG API", version="1.0", lifespan=lifespan)


# ---------------------------------------------------------------- 資料結構
class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=500, examples=["我112入學，外系學分可以抵幾學分？"])
    year: int | None = Field(default=None, ge=90, le=130, description="入學學年度（民國年，例如 112）")
    program: Program | None = Field(default=None, description="未給時為碩士班；問句寫了「碩專」以問句為準")


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=500, examples=["外系學分上限"])
    year: int | None = Field(default=None, ge=90, le=130,
                             description="入學學年度；不給就不依學年度過濾（各學年度版本可能混在一起）")
    program: Program = "碩士班"
    k: int = Field(default=GEN_TOP_K, ge=1, le=10, description="回傳幾個不同條文")


class Part(BaseModel):
    chunk_id: str
    label: str
    text: str


class Source(BaseModel):
    n: int
    title: str
    article_no: str
    level: str
    scope: str = Field(description="適用的入學學年度範圍")
    programs: list[str]
    office: str
    url: str
    chunk_ids: list[str]
    parts: list[Part]


class QueryOut(BaseModel):
    status: Literal["answer", "ask_year"]
    text: str = Field(description="回答；status=ask_year 時是反問學年度的訊息")
    year: int | None
    program: str
    year_source: str = Field(description="question：問句裡寫的；ui：請求帶的 year；空字串：沒有")
    year_topics: list[str]
    sources: list[Source]
    usage: dict


class SearchOut(BaseModel):
    year: int | None
    program: str
    sources: list[Source]


# ---------------------------------------------------------------- 端點
@app.post("/query", response_model=QueryOut)
def query(body: QueryIn) -> dict:
    try:
        a = pipeline.answer(body.question, ui_year=body.year, ui_program=body.program)
    except RuntimeError as e:           # Ollama 沒開、逾時、沒有 API key
        raise HTTPException(status_code=503, detail=str(e)) from e
    return asdict(a)


@app.post("/search", response_model=SearchOut)
def search(body: SearchIn) -> dict:
    return {"year": body.year, "program": body.program,
            "sources": pipeline.search(body.query, body.year, body.program, body.k)}


@app.get("/health")
def health() -> dict:
    return {"retriever": pipeline._retriever is not None, "llm": llm_status()}


def llm_status() -> dict:
    if LLM_PROVIDER != "ollama":
        return {"provider": LLM_PROVIDER, "ok": True, "message": "LLM：Claude API"}
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        names = [m["name"] for m in r.json().get("models", [])]
    except requests.RequestException:
        return {"provider": "ollama", "ok": False, "message": "連不到 Ollama，請先開啟 Ollama"}
    if OLLAMA_MODEL not in names:
        return {"provider": "ollama", "ok": False,
                "message": f"Ollama 有在跑，但沒有 {OLLAMA_MODEL}（請執行 ollama pull {OLLAMA_MODEL}）"}
    return {"provider": "ollama", "ok": True, "message": f"{OLLAMA_MODEL} 就緒"}
