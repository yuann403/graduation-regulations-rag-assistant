"""MCP server：讓 Claude Code / Claude Desktop 等 MCP client 直接查畢業規定。

用法（API 要先在跑：uvicorn src.api:app --port 8000）:
    claude mcp add nchu-regs -- <rag 環境的 python> <專案路徑>/src/mcp_server.py
之後在 Claude Code 裡直接問「我112入學，外系學分可以抵幾學分？」。

設計:
    - 只暴露「檢索」，不暴露「生成」：MCP client 本身就有 LLM，條文交給它組答案即可，
      不必再經過本機 7B；生成的品質由 client 端的模型決定。
    - 打 API 的 /search，不直接 import pipeline：bge-m3 只在 API 載入一次，
      這支程式很輕、啟動快，也不必和 API 各佔一份記憶體。
    - 「缺學年度要反問」沿用 slots 的規則：該問而沒給學年度時不檢索，回傳提示，
      讓 client 端的 LLM 去問使用者（取代網頁裡手寫的多輪反問）。
    - 透過 stdio 和 client 溝通，所以 stdout 不能印任何東西。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated, Literal

import requests
from pydantic import Field

# 讓 client 用絕對路徑啟動（python …/src/mcp_server.py）時也找得到 src 套件
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from src import slots  # noqa: E402

API_URL = os.environ.get("API_URL", "http://localhost:8000")

mcp = MCPServer(
    "nchu-grad-regulations",
    instructions=(
        "查詢國立中興大學資訊管理學系碩士班（含碩士在職專班）畢業相關規定的工具。"
        "涵蓋畢業學分、外系學分、英文門檻、論文口試與學位考試、學術倫理、抵免、離校等。"
        "不涵蓋其他系所與大學部的規定。"
    ),
)


@mcp.tool()
def search_regulation(
    question: Annotated[str, Field(description="使用者的問題，用完整的一句話（例如「外系學分最多可以承認幾學分」），"
                                               "不要只給關鍵字；太短的查詢檢索效果較差")],
    year: Annotated[int | None, Field(ge=90, le=130, description="入學學年度（民國年，例如 112）。"
                                                                 "使用者有說就一定要帶；不知道就留空")] = None,
    program: Annotated[Literal["碩士班", "碩專班"], Field(description="學制；碩士在職專班填「碩專班」")] = "碩士班",
) -> str:
    """查中興大學資管系碩士班的畢業規定條文，回傳相關條文原文、適用學年度與出處網址。

    使用方式：
    - 畢業學分、外系學分、必修、英文門檻等規定依「入學學年度」而不同。若工具回覆需要學年度，
      請先問使用者是哪一學年度入學，再帶 year 重新查詢；不要自行假設學年度。
    - 只能依據回傳的條文回答；條文沒寫的事，說明現有規章未涵蓋，並建議洽詢相關處室。
    - 回答時標註引用的來源編號與文件名稱，並附上出處網址。
    - 比較不同學年度的規定時，分別帶不同的 year 各查一次。
    """
    s = slots.extract(question, year, program)
    if s.needs_year:
        return (f"「{'、'.join(s.year_topics)}」的規定依入學學年度而不同，未提供學年度時無法給出正確答案。"
                "請先詢問使用者的入學學年度（以及是否為碩士在職專班），再帶 year 參數重新查詢。")

    try:
        r = requests.post(f"{API_URL}/search", timeout=60,
                          json={"query": question, "year": s.year, "program": s.program})
        r.raise_for_status()
    except requests.RequestException as e:
        return f"查詢服務無法使用（{API_URL}）：{e}。請確認 API 已啟動：uvicorn src.api:app --port 8000"

    sources = r.json()["sources"]
    if not sources:
        return "查無相關條文。"
    who = f"{s.year} 學年度入學" if s.year else "未指定學年度"
    blocks = [f"檢索條件：{who}・{s.program}。以下為相關條文（依相關程度排序）："]
    for src in sources:
        body = "\n".join(f"（{pt['label']}）{pt['text']}" if pt["label"] else pt["text"] for pt in src["parts"])
        blocks.append(f"[{src['n']}] {src['title']}｜{src['article_no']}\n"
                      f"適用：{src['scope']}之{'、'.join(src['programs'])}｜層級：{src['level']}｜主責：{src['office']}\n"
                      f"出處：{src['url']}\n{body}")
    return "\n\n".join(blocks)


if __name__ == "__main__":
    mcp.run()
