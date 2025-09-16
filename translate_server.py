# translate_server.py
import os
import sys
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Literal, cast

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# ===== 環境変数 =====
MODEL_NAME = os.getenv("OPENAI_MODEL", "pfnet/plamo-2-translate")
API_KEY = os.getenv("OPENAI_API_KEY", "")  # 互換のため受け取るが使わない(全通し)
STOP_STR = os.getenv("PLAMO_STOP_STR", "<|plamo:op|>")
DTYPE = cast(
    "Literal['auto', 'half', 'float16', 'bfloat16', 'float', 'float32']",
    os.getenv("DTYPE", "bfloat16"),
)
MAX_LEN = int(os.getenv("MAX_MODEL_LEN", "20000"))
DEBUG_LOG = os.getenv("DEBUG_LOG", "0") == "1"  # 1で詳細ログ


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPIアプリケーションのライフサイクル管理."""
    # Startup
    _startup(app)
    yield
    # Shutdown (if needed)


app = FastAPI(
    title="PLaMo vLLM minimal /v1/chat/completions (no auth)", lifespan=lifespan
)


def _dbg(msg: str) -> None:
    if DEBUG_LOG:
        print(msg, file=sys.stderr, flush=True)  # noqa: T201


def _log_block(req_id: str, label: str, content: str) -> None:
    """改行を可視化せず、**全文**をそのまま出力.

    長文でも省略なし。
    """
    if not DEBUG_LOG:
        return
    print(  # noqa: T201
        f"[{req_id}] ===== {label} (len={len(content)}) =====",
        file=sys.stderr,
        flush=True,
    )
    # そのまま出力(可視化しない)  # noqa: ERA001
    print(content, file=sys.stderr, flush=True)  # noqa: T201
    print(f"[{req_id}] ===== END {label} =====", file=sys.stderr, flush=True)  # noqa: T201


# ===== 起動時: トークナイザ & vLLM をロード、停止IDを決定 =====
def _startup(app: FastAPI) -> None:
    tok = AutoTokenizer.from_pretrained(  # type: ignore[var-annotated]
        MODEL_NAME, trust_remote_code=True, use_fast=False
    )
    app.state.tokenizer = tok

    # STOP_STR をトークナイズし、BOS を除いた末尾トークンを停止IDに採用
    ids: list[int] = cast(
        "list[int]",
        tok.encode(STOP_STR, add_special_tokens=False)  # type: ignore[attr-defined]
        or tok.encode(STOP_STR, add_special_tokens=True),  # type: ignore[attr-defined]
    )
    bos_id: int | None = getattr(tok, "bos_token_id", None)  # type: ignore[arg-type]
    stop_id: int | None = None
    for tid in reversed(ids):
        if bos_id is None or tid != bos_id:
            stop_id = int(tid)
            break
    if stop_id is None:
        stop_id = 4  # 最後の砦
    app.state.stop_token_id = stop_id

    app.state.llm = LLM(
        model=MODEL_NAME,
        trust_remote_code=True,
        dtype=DTYPE,
        max_model_len=MAX_LEN,
    )

    _dbg(
        f"[startup] model={MODEL_NAME} stop_str={STOP_STR!r} "
        f"tokens={ids} -> stop_id={stop_id}"
    )


@app.get("/health")
def health() -> dict[str, str | int]:
    """ヘルスチェックエンドポイント."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "stop_str": STOP_STR,
        "stop_id": app.state.stop_token_id,
    }


# ===== OpenAI 互換: /v1/chat/completions =====
class ChatMessage(BaseModel):
    """OpenAI互換のチャットメッセージモデル."""

    role: str
    content: str


class ChatCompletionsRequest(BaseModel):
    """OpenAI互換のチャット補完リクエストモデル."""

    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int | None = 256
    temperature: float | None = 0.0
    top_p: float | None = 1.0
    stream: bool | None = False
    stop: str | list[str] | None = None
    stop_token_ids: list[int] | None = None


def _build_plamo_prompt(user_text: str) -> str:
    """PLaMo 公式の vLLM 例に準拠.

    <|plamo:op|>dataset
    translation
    <|plamo:op|>input lang=English
    <SOURCE>
    <|plamo:op|>output lang=Japanese
    すでに完全プロンプト(dataset から始まる)の場合は素通し。
    そうでなければ content を解析して上記形に正規化する。
    """
    s = (user_text or "").strip()

    # 既に完全プロンプトならそのまま使用
    if s.lstrip().startswith(f"{STOP_STR}dataset"):
        return s

    # 解析: 先頭の input 行、output 行、間の原文
    lines = s.splitlines()
    input_line = None
    output_line = None
    content_lines: list[str] = []

    if lines and lines[0].lower().startswith("input lang="):
        input_line = lines[0].strip()
        start_idx = 1
    else:
        input_line = "input lang=English"
        start_idx = 0

    output_idx = None
    for idx in range(start_idx, len(lines)):
        if lines[idx].lower().startswith("output lang="):
            output_idx = idx
            output_line = lines[idx].strip()
            break

    if output_line is None:
        output_line = "output lang=Japanese"
        content_lines = lines[start_idx:]
    else:
        content_lines = lines[start_idx:output_idx]

    source_text = "\n".join(content_lines).rstrip()

    return (
        f"{STOP_STR}dataset\n"
        f"translation\n"
        f"{STOP_STR}{input_line}\n"
        f"{source_text}\n"
        f"{STOP_STR}{output_line}\n"
    )


def _guess_translation(text: str) -> str:
    """ログ用の"翻訳結果の推定".

    - 先頭の 'output lang=...' 行が混ざったら捨てる
    - STOP_STR が万一混入していたら手前で切る
    返り値はログ用途のみ。レスポンス本文は変更しない。
    """
    t = (text or "").strip()
    # 先頭に output 行や STOP_STR が残っている場合は落とす
    while True:
        if not t:
            break
        first = t.splitlines()[0]
        if first.lower().startswith("output lang=") or first.startswith(STOP_STR):
            t = "\n".join(t.splitlines()[1:]).lstrip()
            continue
        break
    if STOP_STR in t:
        t = t.split(STOP_STR, 1)[0].rstrip()
    return t


@app.post("/v1/chat/completions")
def chat_completions(  # noqa: C901
    req: ChatCompletionsRequest,
    _authorization: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    """OpenAI互換のチャット補完エンドポイント."""
    # 認証は全通し。ヘッダを受け取るだけ。
    req_id = uuid.uuid4().hex[:8]

    # pdf2zh は単発の user メッセージ想定
    user_text = ""
    for m in reversed(req.messages):
        if m.role.lower() == "user":
            user_text = m.content or ""
            break
    if not user_text.strip():
        raise HTTPException(
            status_code=400, detail="messages[].content (user) is required"
        )

    prompt = _build_plamo_prompt(user_text)

    # 停止条件の冗長化(文字列+ID)  # noqa: ERA001
    stop_list = [STOP_STR]
    if isinstance(req.stop, str) and req.stop not in stop_list:
        stop_list.append(req.stop)
    elif isinstance(req.stop, list):
        for s in req.stop:
            if s not in stop_list:
                stop_list.append(s)

    stop_ids = [app.state.stop_token_id]
    if isinstance(req.stop_token_ids, list):
        for tid in req.stop_token_ids:
            if tid not in stop_ids:
                stop_ids.append(tid)

    sp = SamplingParams(
        max_tokens=int(req.max_tokens or 256),
        temperature=float(req.temperature or 0.0),
        top_p=float(req.top_p or 1.0),
        stop=stop_list,
        stop_token_ids=stop_ids,
    )

    if req.stream:
        raise HTTPException(status_code=400, detail="stream=true is not supported")

    _dbg(f"[{req_id}] === REQUEST ===")
    _dbg(
        f"[{req_id}] model={MODEL_NAME} temp={sp.temperature} "
        f"top_p={sp.top_p} max_tokens={sp.max_tokens}"
    )
    _dbg(f"[{req_id}] stop={stop_list} stop_token_ids={stop_ids}")
    _log_block(req_id, "user_text", user_text)
    _log_block(req_id, "prompt", prompt)

    outs = app.state.llm.generate([prompt], sampling_params=sp)
    out = outs[0].outputs[0]
    text = out.text
    finish_reason = (
        "length"
        if (out.finish_reason and "length" in str(out.finish_reason).lower())
        else "stop"
    )

    guess = _guess_translation(text)
    _dbg(f"[{req_id}] === OUTPUT ===")
    _dbg(f"[{req_id}] finish_reason={finish_reason}")
    _log_block(req_id, "raw_out", text)
    _log_block(req_id, "trans_guess", guess)

    resp = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        },
    }
    return JSONResponse(resp)
