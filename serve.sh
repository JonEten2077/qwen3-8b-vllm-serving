#!/usr/bin/env bash
set -euo pipefail

# 1. Надёжный автопоиск папки модели Qwen3-8B в /kaggle/input (независимо от глубины и пробелов в имени)
MODEL_PATH="${MODEL_PATH:-}"
if [ -z "$MODEL_PATH" ]; then
    MODEL_PATH=$(python3 -c '
import os
for root, dirs, files in os.walk("/kaggle/input"):
    if "config.json" in files and "qwen" in root.lower() and "8b" in root.lower():
        print(root)
        break
')
fi
if [ -z "$MODEL_PATH" ]; then
    MODEL_PATH="Qwen/Qwen3-8B"
fi
echo "Using MODEL_PATH: $MODEL_PATH"

# 2. Офлайн-установка vLLM из подключённого датасета (если пакет ещё не установлен в образе)
if ! python3 -c "import vllm" >/dev/null 2>&1; then
    WHL_DIR=$(python3 -c '
import os
for root, dirs, files in os.walk("/kaggle/input"):
    if any(f.startswith("vllm-") and f.endswith(".whl") for f in files):
        print(root)
        break
')
    if [ -n "$WHL_DIR" ]; then
        mkdir -p /tmp/wheels
        for f in "$WHL_DIR"/*.whl; do
            base=$(basename "$f")
            fixed=$(echo "$base" | sed -E 's/([0-9])cu/\1+cu/g')
            cp -n "$f" "/tmp/wheels/$fixed"
        done
        pip uninstall -y torchaudio >/dev/null 2>&1 || true
        pip install --no-index --ignore-requires-python --find-links=/tmp/wheels vllm
    fi
fi

# 3. Остановка предыдущих процессов сервера при перезапуске
pkill -9 -f '[v]llm.entrypoints' >/dev/null 2>&1 || true
pkill -9 -f '[E]ngineCore' >/dev/null 2>&1 || true
pkill -9 -f '[r]outer_8000.py' >/dev/null 2>&1 || true
sleep 2

# 4. Запуск vLLM на 2xT4 (Pipeline Parallelism = 2, Prefix Caching, Chunked Prefill)
python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "qwen3-8b" \
    --host 0.0.0.0 \
    --port 8001 \
    --dtype half \
    --pipeline-parallel-size 2 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 6144 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 16 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --no-enable-log-requests \
    > /tmp/vllm.log 2>&1 &

# 5. Асинхронный HTTP-роутер на порту 8000 (удержание TPOT в SLA и backpressure 429 Retry-After)
cat << 'EOF' > /tmp/router_8000.py
import aiohttp
from aiohttp import web

BACKEND = "http://localhost:8001"
in_flight = 0
MAX_IN_FLIGHT = 12

async def proxy_handler(request):
    global in_flight
    path = request.path_qs
    method = request.method
    body = await request.read()

    if method == "POST" and ("completions" in path):
        if in_flight >= MAX_IN_FLIGHT:
            return web.Response(
                status=429,
                text='{"error": {"message": "Server busy, retry shortly"}}',
                headers={"Retry-After": "1", "Content-Type": "application/json"},
            )

    target_url = BACKEND + path
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}

    in_flight += 1
    try:
        session = request.app["client_session"]
        async with session.request(method, target_url, data=body, headers=headers) as resp:
            resp_headers = {
                k: v for k, v in resp.headers.items()
                if k.lower() not in ("transfer-encoding", "content-encoding", "content-length")
            }
            if "text/event-stream" in resp.headers.get("Content-Type", ""):
                stream_resp = web.StreamResponse(status=resp.status, headers=resp_headers)
                await stream_resp.prepare(request)
                async for chunk in resp.content.iter_any():
                    if chunk:
                        await stream_resp.write(chunk)
                await stream_resp.write_eof()
                return stream_resp
            else:
                data = await resp.read()
                return web.Response(status=resp.status, body=data, headers=resp_headers)
    finally:
        in_flight -= 1

async def on_startup(app):
    timeout = aiohttp.ClientTimeout(total=600, sock_connect=10, sock_read=120)
    app["client_session"] = aiohttp.ClientSession(timeout=timeout, trust_env=False)

async def on_cleanup(app):
    await app["client_session"].close()

app = web.Application(client_max_size=64 * 1024 * 1024)
app.on_startup.append(on_startup)
app.on_cleanup.append(on_cleanup)
app.router.add_route("*", "/{tail:.*}", proxy_handler)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8000, access_log=None)
EOF

python3 /tmp/router_8000.py > /tmp/router.log 2>&1 &

# 6. Ожидание готовности обоих сервисов перед выходом
echo "Waiting for vLLM (8001) and Router (8000)..."
for i in $(seq 1 180); do
    if curl -sf --noproxy '*' http://localhost:8001/health >/dev/null 2>&1 && \
       curl -sf --noproxy '*' http://localhost:8000/health >/dev/null 2>&1; then
        echo "Server ready at http://localhost:8000"
        exit 0
    fi
    sleep 2
done

echo "Startup timeout. See /tmp/vllm.log"
exit 1
