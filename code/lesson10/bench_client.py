"""
第十课练习 C：vLLM OpenAI 兼容 API 压测客户端
=============================================
用法: python bench_client.py [并发数] [请求总数]
例:   python bench_client.py 8 32
前置: vLLM 服务已启动（vllm_serve.sh）
"""
import sys
import time
import threading
import requests

BASE = "http://localhost:8000/v1/chat/completions"
CONCURRENCY = int(sys.argv[1]) if len(sys.argv) > 1 else 8
TOTAL = int(sys.argv[2]) if len(sys.argv) > 2 else 32

results = []
lock = threading.Lock()

def worker():
    while True:
        with lock:
            if len(results) >= TOTAL:
                return
        t0 = time.time()
        try:
            r = requests.post(BASE, json={
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "messages": [{"role": "user", "content": "用三句话介绍深度学习。"}],
                "max_tokens": 64,
                "temperature": 0.7,
            }, timeout=120)
            dt = time.time() - t0
            usage = r.json().get("usage", {})
            out_tokens = usage.get("completion_tokens", 0) or 0
            with lock:
                results.append((dt, out_tokens))
        except Exception as e:
            with lock:
                results.append((time.time() - t0, -1))

threads = [threading.Thread(target=worker) for _ in range(CONCURRENCY)]
t0 = time.time()
for t in threads:
    t.start()
for t in threads:
    t.join()
wall = time.time() - t0

ok = [r for r in results if r[1] > 0]
fail = len(results) - len(ok)
total_tokens = sum(r[1] for r in ok)
avg_latency = sum(r[0] for r in ok) / len(ok) if ok else 0

print(f"并发={CONCURRENCY}  完成={len(ok)}/{TOTAL}  失败={fail}  总耗时={wall:.1f}s")
print(f"输出吞吐: {total_tokens / wall:.1f} tokens/s")
print(f"平均单请求延迟: {avg_latency * 1000:.0f} ms")
print(f"单请求吞吐: {total_tokens / max(wall, 1e-9):.1f} tokens/s 对整体")
