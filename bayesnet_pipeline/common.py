"""Shared helpers: Gemini calls with retries, rate limiting, a resumable response cache, and JSON I/O."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

DEFAULT_OUT = Path(__file__).resolve().parent / "output" / "ddxplus"

# Settings used for every LLM call in the paper.
MODEL = "gemini-3.8-flash"
TEMPERATURE = 1.0
THINKING_LEVEL = "medium"
CONCURRENCY = 8
REQUESTS_PER_MINUTE = 30.0
VALIDATION_RETRIES = 2
TRANSIENT_RETRIES = 4
RETRY_BASE_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 300  # a stuck request is abandoned and retried


class ValidationError(ValueError):
    """The model answered, but the answer is unusable; retried with a correction."""


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory shared by all stages")
    parser.add_argument("--model", default=MODEL, help="Gemini model name")
    return parser


# --------------------------------------------------------------------------- LLM


async def call_llm(model: str, system_prompt: str, user_prompt: str, output_type: type[BaseModel]) -> BaseModel:
    from pydantic_ai import Agent
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    agent = Agent(
        GoogleModel(model, provider=GoogleProvider(api_key=api_key)),
        output_type=output_type,
        retries=VALIDATION_RETRIES,
        system_prompt=system_prompt,
    )
    settings = {
        "temperature": TEMPERATURE,
        "google_thinking_config": {"thinking_level": THINKING_LEVEL, "include_thoughts": False},
    }
    result = await agent.run(user_prompt, model_settings=settings)
    return result.output


def is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status in {408, 429, 500, 502, 503, 504}:
        return True
    message = str(exc).casefold()
    return any(
        marker in message
        for marker in ("resource_exhausted", "rate limit", "quota", "timed out", "timeout", "temporarily unavailable")
    )


@dataclass
class Task:
    """One LLM request. ``parse`` turns the model output into a JSON-serialisable result
    and raises ``ValidationError`` when the output must be corrected; the request is then
    retried with ``correction`` (``{error}`` is replaced by the error) appended to the prompt."""

    system_prompt: str
    user_prompt: str
    output_type: type[BaseModel]
    parse: Callable[[BaseModel], Any]
    correction: str

    @property
    def key(self) -> str:
        return hashlib.sha256(f"{self.system_prompt}\0{self.user_prompt}".encode()).hexdigest()


class RateLimiter:
    """Bounds concurrency and evenly spaces request starts."""

    def __init__(self, concurrency: int, requests_per_minute: float):
        self.semaphore = asyncio.Semaphore(concurrency)
        self.interval = 60.0 / requests_per_minute
        self.next_start = 0.0
        self.lock = asyncio.Lock()

    async def __aenter__(self) -> None:
        await self.semaphore.acquire()
        async with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_start - now)
            self.next_start = max(now, self.next_start) + self.interval
        if delay:
            await asyncio.sleep(delay)

    async def __aexit__(self, *exc: object) -> None:
        self.semaphore.release()


async def _run_one(task: Task, model: str, limiter: RateLimiter) -> Any:
    prompt = task.user_prompt
    validation_used = transient_used = 0
    while True:
        try:
            async with limiter:
                output = await asyncio.wait_for(
                    call_llm(model, task.system_prompt, prompt, task.output_type), REQUEST_TIMEOUT_SECONDS
                )
            return task.parse(output)
        except ValidationError as exc:
            if validation_used >= VALIDATION_RETRIES:
                raise
            validation_used += 1
            prompt = f"{task.user_prompt}\n\nCORRECTION REQUIRED:\n" + task.correction.format(error=exc)
        except Exception as exc:
            if not is_transient_error(exc) or transient_used >= TRANSIENT_RETRIES:
                raise
            await asyncio.sleep(RETRY_BASE_SECONDS * (2**transient_used) + random.random())
            transient_used += 1


def run_tasks(tasks: list[Task], cache_path: Path, model: str) -> list[Any]:
    """Run every task and return results in task order.

    Successful results are appended to ``cache_path`` as they finish; a rerun reuses them
    and only repeats failed requests. Exits with an error if any request still fails.
    """

    cache: dict[str, Any] = {}
    if cache_path.exists():
        for row in read_jsonl(cache_path):
            cache[row["key"]] = row["result"]
    pending = {task.key: task for task in tasks if task.key not in cache}
    if pending:
        print(f"  {len(pending)} LLM request(s), {len(tasks) - len(pending)} cached", flush=True)
    failures: list[str] = []

    async def main() -> None:
        limiter = RateLimiter(CONCURRENCY, REQUESTS_PER_MINUTE)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        done = 0
        with cache_path.open("a", encoding="utf-8") as handle:

            async def worker(key: str, task: Task) -> None:
                nonlocal done
                try:
                    result = await _run_one(task, model, limiter)
                except Exception as exc:  # reported after all requests finish
                    failures.append(f"{type(exc).__name__}: {exc}")
                    return
                cache[key] = result
                handle.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")
                handle.flush()
                done += 1
                if done % 25 == 0 or done == len(pending):
                    print(f"  {done}/{len(pending)} done", flush=True)

            await asyncio.gather(*(worker(key, task) for key, task in pending.items()))

    if pending:
        asyncio.run(main())
    if failures:
        for message in failures[:10]:
            print(f"  failed: {message}", file=sys.stderr)
        sys.exit(f"{len(failures)} request(s) failed; rerun the same command to retry them.")
    return [cache[task.key] for task in tasks]


# --------------------------------------------------------------------------- utilities


def normalize(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).strip().split()).casefold()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"Wrote {path}")


def read_jsonl(path: Path) -> list[Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(path)
    print(f"Wrote {path}")
