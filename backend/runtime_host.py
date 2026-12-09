"""SignalDesk live LLM runtime — used on the sandbox host where the `z-ai` CLI exists.

Falls back automatically: if the CLI is unavailable (as on most hosts), callers
should switch to runtime_offline.py (the deterministic self-contained runtime)
so judge-mode re-runs still work anywhere the app is deployed.
"""
from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path


def llm(system: str, user: str, json_mode: bool = True, retries: int = 4) -> str:
    if json_mode:
        user = user + "\n\nRespond with a single minified JSON object only. No markdown fences, no prose."
    last_err = "unknown"
    for attempt in range(retries):
        out_path = f"/tmp/zai_out_{random.randint(0, 1_000_000)}.json"
        cmd = ["z-ai", "chat", "--system", system, "--prompt", user, "-o", out_path]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=120, text=True)
            p = Path(out_path)
            if p.exists():
                return json.loads(p.read_text())["choices"][0]["message"]["content"]
            last_err = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no output"]
            last_err = str(last_err)
        except Exception as e:  # noqa: BLE001
            last_err = f"{e}"
        # 429 backoff: wait longer each retry
        import time
        time.sleep(20 * (attempt + 1))
    return json.dumps({"error": f"llm_failed: {last_err}"})
