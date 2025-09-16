#!/bin/bash
#PBS -q GPU-S
#PBS -oe
#PBS -m be

cd "${PBS_O_WORKDIR:-$PWD}"
module load cuda/12.8u1

nvidia-smi

export CUDA_DEVICE_ORDER=PCI_BUS_ID

uuid="$CUDA_VISIBLE_DEVICES"
if [[ "$uuid" =~ ^GPU- || "$uuid" =~ ^MIG- ]]; then
  idx=$(nvidia-smi -i "$uuid" --query-gpu=index --format=csv,noheader 2>/dev/null | head -n1)
  export CUDA_VISIBLE_DEVICES=${idx:-0}
fi

echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

export HF_HOME="$PWD/hf-cache"; mkdir -p "$HF_HOME"

echo "サーバ起動開始"

export PYTHONPATH="$PWD:$PYTHONPATH"

# ===== OpenAI 互換クライアント(pdf2zh)が見る環境 =====
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="sk-local"
export OPENAI_MODEL="pfnet/plamo-2-translate"

# PLaMo 停止文字列/IDのデフォルト（必要なら調整）
export PLAMO_STOP_STR="<|plamo:op|>"
export PLAMO_STOP_ID_FALLBACK="4"

# vLLM のdtypeや長さ
export DTYPE="bfloat16"
export MAX_MODEL_LEN="20000"
export DEBUG_LOG=1

# ---- FastAPI（uvicorn）をバックグラウンドで起動 ----
uv run -- python -m uvicorn translate_server:app --host 127.0.0.1 --port 8000 \
  > translate_server.log 2>&1 &


echo "サーバ起動待ち開始"
# ---- ヘルスチェック ----
for i in {1..250}; do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  sleep 2
done
echo "サーバ起動待ち終了"

# （ここから先で pdf2zh を起動するなど、ジョブ本体を続行）
# 例:
# uv run -- pdf2zh test.pdf -li en -lo ja -s openai --prompt ./prompt_plamo.txt -t 1
pdfs=( ./*.pdf )
if (( ${#pdfs[@]} == 0 )); then
  echo "このディレクトリにPDFが見つかりません。"
  exit 0
fi

PROMPT_FILE="./prompt.txt"
SRC_LANG="en"
DST_LANG="ja"

for pdf in "${pdfs[@]}"; do
  echo "Processing: $pdf"
  uv run -- pdf2zh "$pdf" \
    -li "$SRC_LANG" -lo "$DST_LANG" \
    -s openai \
    --prompt "$PROMPT_FILE" \
    -t 1
done
