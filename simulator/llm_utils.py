from __future__ import annotations

import os, re
import asyncio
import aiohttp
import random
import requests
import time
import openai
from pydantic import BaseModel
from typing import Any, Type
import numpy as np
from copy import deepcopy


class LLMClient:
    """An asynchronous client for making API calls to a vLLM server with concurrency control + retries."""
    def __init__(self, url: str, model_name: str, max_concurrent_requests: int = 5):
        self.url = url
        self.model_name = model_name
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self.api_key = os.environ.get('VLLM_API_KEY', 'DoNotAsk')
        assert self.api_key is not None, "VLLM_API_KEY environment variable not set"

    async def _request_with_backoff(self, session: aiohttp.ClientSession, endpoint: str, payload: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        max_delay = 300  # cap at 5 minutes
        delay = 1  # initial delay (1s)

        while True:
            try:
                async with session.post(f"{self.url}{endpoint}", headers=headers, json=payload) as response:
                    # print("🔍 LLM response status:", response.status)
                    # print("🔍 LLM response text:", await response.text())

                    if response.status in (429, 500, 502, 503, 504):  # transient errors
                        raise aiohttp.ClientError(f"Server busy (HTTP {response.status})")

                    response.raise_for_status()
                    return await response.json()

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(f"Request failed: {e}, retrying in {delay:.1f}s...")
                await asyncio.sleep(delay + random.uniform(0, 0.5))  # jitter
                delay = min(delay * 2, max_delay)  # exponential backoff

    async def chat(
        self, session: aiohttp.ClientSession, messages: list[dict],
        max_tokens: int = 512, temperature: float = 0.0, enable_thinking: bool = False,
        top_p: float = 1.0, top_k: int = -1,
        presence_penalty: float = 0.0, frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0
    ) -> str:
        json_data = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "repetition_penalty": repetition_penalty,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            # "seed": 42,
        }
        if messages[-1]['role'] == 'assistant':
            json_data['add_generation_prompt'] = False
            json_data['continue_final_message'] = True

        async with self._semaphore:
            data = await self._request_with_backoff(session, "/v1/chat/completions", json_data)
            return data["choices"][0]['message']['content'].strip()

    async def generate(self, session: aiohttp.ClientSession, prompt: str,
                       max_tokens: int = 512, temperature: float = 0.0) -> str:
        json_data = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        async with self._semaphore:
            data = await self._request_with_backoff(session, "/v1/completions", json_data)
            return data["choices"][0]["text"].strip()


class GeminiClient(object):
    def __init__(self, model_name: str, max_concurrent_requests: int = 5):
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        api_key = os.environ.get('GEMINI_API_KEY')
        assert api_key is not None, "GEMINI_API_KEY environment variable not set"
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        self.model_name = model_name

    async def _request_with_backoff(self, session, payload):
        headers = {"Content-Type": "application/json"}
        max_delay = 300  # cap at 5 minutes
        delay = 1  # initial delay (1s)
        while True:
            try:
                async with session.post(self.url, headers=headers, json=payload) as response:
                    if response.status != 200:
                        print("🔍 Gemini response status:", response.status)
                        print("🔍 Gemini response text:", await response.text())
                    if response.status in (429, 500, 502, 503, 504):  # transient errors
                        raise aiohttp.ClientError(f"Server busy (HTTP {response.status})")
                    response.raise_for_status()
                    return await response.json()
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(f"Request failed: {e}, retrying in {delay:.1f}s...")
                await asyncio.sleep(delay + random.uniform(0, 0.5))  # jitter
                delay = min(delay * 2, max_delay)  # exponential backoff

    async def chat(
        self, session: aiohttp.ClientSession, messages: list[dict],
        max_tokens: int = 512, temperature: float = 0.0, enable_thinking: bool = False,
        top_p: float = 1.0, top_k: int = -1,
        presence_penalty: float = 0.0, frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0
    ) -> str:
        assert messages[-1]['role'] != 'assistant', "GeminiClient does not support continuing generation from a previous assistant message"
        payload = {}
        if messages[0]['role'] == 'system':
            payload['systemInstruction'] = {
                "role": "system", "parts": [{"text": messages[0]['content']}]
            }
            messages = messages[1:]
        payload['contents'] = [{
            'role': 'user' if msg['role'] == 'user' else 'model',
            'parts': [{"text": msg['content']}]
        } for msg in messages if msg['role'] != 'system']
        if 'gemini-3-flash' in self.model_name:
            think_config = {"thinkingLevel": "HIGH" if enable_thinking else "MINIMAL"}
        else:
            think_config = {"thinkingBudget": -1 if enable_thinking else 0}
        payload['generationConfig'] = {
            "temperature": temperature,
            "topP": top_p, "maxOutputTokens": max_tokens,
            "topK": top_k if top_k >= 0 else None,
            "thinkingConfig": think_config,
        }
        async with self._semaphore:
            data = await self._request_with_backoff(session, payload)
            responses = [x['content']['parts'][-1]['text'] for x in data['candidates']]
            return responses[0].strip()


class OpenAIClient(object):
    def __init__(self, model_name: str, max_concurrent_requests: int = 5):
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        api_key = os.environ.get("OPENAI_API_KEY")
        assert api_key is not None, "OPENAI_API_KEY environment variable not set"

        self.api_key = api_key
        self.model_name = model_name
        self.url = "https://api.openai.com/v1/chat/completions"

    # ------------------------------------------------------------------
    # NEW: Sanitizer to remove disallowed chain-of-thought requests
    # ------------------------------------------------------------------
    def _sanitize_prompt(self, text: str) -> str:
        replacements = [
            (r"\binternal reasoning\b", "concise clinical reasoning summary"),
            (r"\breasoning steps\b", "concise clinical rationale"),
            (r"\bchain[- ]?of[- ]?thought\b", "concise justification"),
            (r"Processing Section", "Clinical Reasoning Summary"),
        ]

        out = text
        for pattern, repl in replacements:
            out = re.sub(pattern, repl, out, flags=re.IGNORECASE)

        return out

    # ------------------------------------------------------------------
    async def _request_with_backoff(self, session, payload):
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        max_delay = 300
        delay = 1

        while True:
            try:
                async with session.post(self.url, headers=headers, json=payload) as resp:
                    if resp.status >= 400:
                        try:
                            err_json = await resp.json()
                            print("🔍 OpenAI error body:", err_json)
                        except Exception:
                            text = await resp.text()
                            print("🔍 OpenAI error text:", text)

                    if resp.status in (429, 500, 502, 503, 504):
                        raise aiohttp.ClientError(f"Server busy (HTTP {resp.status})")

                    resp.raise_for_status()
                    return await resp.json()

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(str(e))
                print(f"Request failed: {e}, retrying in {delay:.1f}s...")
                await asyncio.sleep(delay + random.uniform(0, 0.5))
                delay = min(delay * 2, max_delay)

    # ------------------------------------------------------------------
    async def chat(
        self,
        session: aiohttp.ClientSession,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        top_p: float = 1.0, top_k: int = -1,
        presence_penalty: float = 0.0, frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0
    ) -> str:
        assert messages[-1]['role'] != 'assistant', "OpenAIClient does not support continuing generation from a previous assistant message"
        # Convert Gemini-style "model" role → OpenAI "assistant"
        assert not enable_thinking, "OpenAIClient does not support thinking mode"
        openai_messages = []
        for msg in messages:
            role = msg["role"]
            if role == "model":
                role = "assistant"

            sanitized_content = (
                self._sanitize_prompt(msg["content"])
                if isinstance(msg.get("content"), str)
                else msg["content"]
            )

            openai_messages.append({
                "role": role,
                "content": sanitized_content
            })

        payload = {
            "model": self.model_name,
            "messages": openai_messages,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "n": 1,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
        }

        async with self._semaphore:
            data = await self._request_with_backoff(session, payload)
            return data["choices"][0]["message"]["content"].strip()


class XEncoderClient:
    """An asynchronous client for making API calls to a vLLM server with concurrency control + retries."""
    # vLLM 0.8.4 rejects a prompt whose length is exactly max_model_len, so a
    # 512-token encoder must receive at most 511 tokens per request.
    MAX_EMBEDDING_TOKENS = 511

    def __init__(self, url: str, model_name: str, max_concurrent_requests: int = 5):
        self.url = url
        self.model_name = model_name
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._tokenizer = None
        self.api_key = os.environ.get('VLLM_API_KEY', 'DoNotAsk')
        assert self.api_key is not None, "VLLM_API_KEY environment variable not set"

    def _tokenize_embedding_inputs(self, inputs: list[str]) -> list[list[int]]:
        """Tokenize inputs locally, retaining their leftmost tokens."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._tokenizer.truncation_side = "right"

        return self._tokenizer(
            inputs,
            add_special_tokens=True,
            truncation=True,
            max_length=self.MAX_EMBEDDING_TOKENS,
            padding=False,
        )["input_ids"]

    async def _request_with_backoff(self, session: aiohttp.ClientSession, endpoint: str, payload: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        max_delay = 300  # cap at 5 minutes
        delay = 1  # initial delay (1s)

        while True:
            try:
                async with session.post(f"{self.url}{endpoint}", headers=headers, json=payload) as response:
                    # print("🔍 XEncoder response status:", response.status)
                    # print("🔍 XEncoder response text:", await response.text())
                    if response.status in (429, 500, 502, 503, 504):  # transient errors
                        raise aiohttp.ClientError(f"Server busy (HTTP {response.status})")

                    response.raise_for_status()
                    return await response.json()

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(f"Request failed: {e}, retrying in {delay:.1f}s...")
                await asyncio.sleep(delay + random.uniform(0, 0.5))  # jitter
                delay = min(delay * 2, max_delay)  # exponential backoff

    async def score(self, session: aiohttp.ClientSession, text_1: list[str], text_2: list[str]):
        json_data = {
            "model": self.model_name,
            "text_1": text_1,
            "text_2": text_2,
            "truncate_prompt_tokens": 504,
            # "encoding_format": "float"
        }
        async with self._semaphore:
            data = await self._request_with_backoff(session, "/score", json_data)
            return [x['score'] for x in data['data']]

    def normalize_embeddings(self, embeddings: list[list[float]]):
        norm_embeddings = []
        for embedding in embeddings:
            norm_embeddings.append(embedding / np.linalg.norm(embedding))
        return norm_embeddings

    async def embed(self, session: aiohttp.ClientSession, inputs: list[str]):
        json_data = {
            "model": self.model_name,
            "input": self._tokenize_embedding_inputs(inputs),
            "normalize": True,
        }
        async with self._semaphore:
            data = await self._request_with_backoff(session, "/v1/embeddings", json_data)
            return self.normalize_embeddings([x['embedding'] for x in data['data']])

    def sync_embed(self, inputs: list[str]):
        json_data = {
            "model": self.model_name,
            "input": self._tokenize_embedding_inputs(inputs),
            "normalize": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        response = None
        while True:
            try:
                response = requests.post(f"{self.url}/v1/embeddings", headers=headers, json=json_data)
                if response.status_code in (429, 500, 502, 503, 504):
                    raise requests.RequestException(f"Server busy (HTTP {response.status_code})")
                response.raise_for_status()
                break
            except requests.RequestException as e:
                print(f"Request failed: {e}, retrying...")
                response = None
                time.sleep(1 + random.uniform(0, 0.5))  # simple backoff

        if response:
            response = response.json()
            return self.normalize_embeddings([x['embedding'] for x in response['data']])
        else:
            return None


# ---------------- Outlines integration ---------------- #


class LLMClientWithOutlines(object):
    def __init__(self, url: str, model_name: str, max_concurrent_requests: int = 5):
        self._openai_client = openai.AsyncOpenAI(
            api_key=os.environ.get("VLLM_API_KEY", "DoNotAsk"),
            base_url=f"{url}/v1",
        )
        self._model_name = model_name
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._collect_request_metrics = False
        self._request_metrics = []
        if 'Qwen/Qwen3.6-122B' in self._model_name:
            print("Thinking over-ride: Thinking will be disabled.")

    def enable_request_metrics(self, enabled: bool = True):
        """Enable lightweight per-attempt latency and token accounting.

        Collection is opt-in so normal simulation runs do not retain one metric
        dictionary per request.  The replay benchmark drains this buffer after
        every agent action, which also makes attribution unambiguous at
        concurrency one.
        """
        self._collect_request_metrics = enabled
        if not enabled:
            self._request_metrics.clear()

    def drain_request_metrics(self) -> list[dict]:
        """Return all collected request metrics and clear the buffer."""
        metrics = self._request_metrics
        self._request_metrics = []
        return metrics

    @staticmethod
    def _usage_metric_fields(response) -> dict:
        usage = getattr(response, "usage", None)
        if usage is None:
            return {
                "usage_available": False,
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "cached_tokens": None,
                "reasoning_tokens": None,
            }

        prompt_details = getattr(usage, "prompt_tokens_details", None)
        completion_details = getattr(usage, "completion_tokens_details", None)
        return {
            "usage_available": True,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
            "cached_tokens": getattr(prompt_details, "cached_tokens", None),
            "reasoning_tokens": getattr(completion_details, "reasoning_tokens", None),
        }

    def _record_request_metric(
        self,
        *,
        started_at: float,
        attempt: int,
        session_id: str | None,
        output_type: Type[BaseModel] | None,
        response=None,
        error: Exception | None = None,
    ):
        if not self._collect_request_metrics:
            return

        metric = {
            "latency_seconds": time.perf_counter() - started_at,
            "attempt": attempt,
            "session_id": session_id,
            "output_schema": output_type.__name__ if output_type is not None else None,
            "success": error is None,
            "error_type": type(error).__name__ if error is not None else None,
        }
        metric.update(self._usage_metric_fields(response))
        self._request_metrics.append(metric)

    def get_thinking_params(self, enable_thinking: bool) -> dict:
        if 'Qwen3' in self._model_name:
            return {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        return {}

    @staticmethod
    def _get_reasoning_text(message) -> str | None:
        """Read reasoning text from current and legacy vLLM responses."""
        reasoning = getattr(message, "reasoning", None)
        if reasoning is None:
            reasoning = getattr(message, "reasoning_content", None)
        return reasoning

    async def generate(
        self,
        messages: list[dict],
        output_type: Any,
        max_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        top_p: float = 1.0,
        top_k: int = -1,
        max_retries: int = 4,
        session_id: str | None = None,
        return_reasoning: bool = False,
    ) -> Any:
        inference_kwargs = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        inference_kwargs["extra_body"] = self.get_thinking_params(enable_thinking)
        # if enable_thinking:
        #     inference_kwargs["extra_body"] = {
        #         "chat_template_kwargs": {"thinking": True}
        #     }

        # if 'Qwen/Qwen3.6-122B' in self._model_name:
        #     inference_kwargs["extra_body"] = {
        #         "chat_template_kwargs": {"thinking": False}
        #     }

        request_kwargs = {
            "output_type": output_type,
            "inference_kwargs": inference_kwargs,
            "max_retries": max_retries,
            "session_id": session_id,
        }
        if return_reasoning:
            request_kwargs["return_reasoning"] = True

        async with self._semaphore:
            return await self._request_with_backoff(
                messages,
                **request_kwargs,
            )

    async def _request_with_backoff(
        self,
        messages: list[dict],
        output_type: Type[BaseModel] | None = None,
        inference_kwargs: dict | None = None,
        max_retries: int = 4,
        session_id: str | None = None,
        return_reasoning: bool = False,
    ):
        max_delay = 60
        delay = 1
        last_error = None

        # Build response_format from the Pydantic model's JSON schema
        response_format = None
        if output_type is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": output_type.__name__,
                    "schema": output_type.model_json_schema(),
                },
            }

        for attempt in range(max_retries):
            attempt_started_at = time.perf_counter()
            try:
                kwargs = {
                    "model": self._model_name,
                    "messages": messages,
                    **(inference_kwargs or {}),
                }
                if response_format is not None:
                    kwargs["response_format"] = response_format
                if session_id:
                    kwargs["extra_headers"] = {"X-Session-Id": session_id}
                response = await self._openai_client.chat.completions.create(**kwargs)
                message = response.choices[0].message
                content = message.content
                self._record_request_metric(
                    started_at=attempt_started_at,
                    attempt=attempt + 1,
                    session_id=session_id,
                    output_type=output_type,
                    response=response,
                )
                if return_reasoning:
                    return content, self._get_reasoning_text(message)
                return content

            except Exception as e:
                self._record_request_metric(
                    started_at=attempt_started_at,
                    attempt=attempt + 1,
                    session_id=session_id,
                    output_type=output_type,
                    error=e,
                )
                last_error = e
                print(
                    "LLM request failed (attempt %s/%s): %s",
                    attempt + 1,
                    max_retries,
                    repr(e),
                )

            if attempt < max_retries - 1:
                sleep_for = delay + random.uniform(0, 0.5)
                await asyncio.sleep(sleep_for)
                delay = min(delay * 2, max_delay)

        print("LLM request failed after %s attempts: %s", max_retries, repr(last_error))
        if return_reasoning:
            return '', None
        return ''

    async def generate_with_retries(
        self,
        messages: list[dict],
        temperature,
        output_type: Type[BaseModel],
        max_tokens,
        enable_thinking,
        output_context=None,
        session_id: str | None = None,
        return_reasoning: bool = False,
    ):
        """Generate and validate a structured response.

        When ``return_reasoning`` is true, return ``(output, reasoning)``;
        otherwise preserve the existing return value of ``output`` only.
        """
        temperatures = [temperature, 0.2, 0.3, 0.5, 0.6, 0.6, 0.6]
        for temperature in temperatures:
            reasoning, output = None, None
            try:
                generated = await self.generate(
                    messages,
                    output_type=output_type,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                    session_id=session_id,
                    return_reasoning=return_reasoning,
                )
                if return_reasoning:
                    output, reasoning = generated
                else:
                    output = generated
                if output_context is None:
                    output = output_type.model_validate_json(output)
                else:
                    output = output_type.model_validate_json(output, context=output_context)

                if return_reasoning:
                    return output, reasoning
                return output

            except Exception as exc:
                print(
                    f"Error generating response at temperature {temperature}: {exc}\n\n{output}\n\n{reasoning}\n\n"
                )
                continue
        return None


class DeepSeekV4ClientWithTools(LLMClientWithOutlines):
    """DeepSeek V4 client that uses function calls for structured generation.

    DeepSeek V4 does not require the server-side ``response_format=json_schema``
    implementation used by :class:`LLMClientWithOutlines`. Instead, a Pydantic
    schema is exposed as the arguments of a synthetic function. Only arguments
    from an actual call to that function are accepted as structured output.
    """

    _STRUCTURED_OUTPUT_TOOL = "emit_structured_response"

    @staticmethod
    def _messages_requiring_tool_call(messages: list[dict]) -> list[dict]:
        instruction = (
            "When answering the latest user request, you must call the "
            f"`{DeepSeekV4ClientWithTools._STRUCTURED_OUTPUT_TOOL}` function. "
            "Do not provide the answer as ordinary text."
        )
        prepared = deepcopy(messages)
        if prepared and prepared[0].get("role") == "system":
            content = prepared[0].get("content", "")
            prepared[0]["content"] = f"{content}\n\n{instruction}".strip()
        else:
            prepared.insert(0, {"role": "system", "content": instruction})
        return prepared

    @classmethod
    def _structured_output_tool(
        cls, output_type: Type[BaseModel]
    ) -> dict:
        return {
            "type": "function",
            "function": {
                "name": cls._STRUCTURED_OUTPUT_TOOL,
                "description": (
                    "Return the final response using the required structured "
                    "schema."
                ),
                "parameters": output_type.model_json_schema(),
            },
        }

    async def generate(
        self,
        messages: list[dict],
        output_type: Any,
        max_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        top_p: float = 1.0,
        top_k: int = -1,
        max_retries: int = 4,
        session_id: str | None = None,
        return_reasoning: bool = False,
    ) -> Any:
        request_kwargs = {
            "model": self._model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "extra_body": {
                "thinking": {
                    "type": "enabled" if enable_thinking else "disabled"
                }
            },
        }
        if top_k >= 0:
            request_kwargs["extra_body"]["top_k"] = top_k
        if session_id:
            request_kwargs["extra_headers"] = {"X-Session-Id": session_id}

        if output_type is not None:
            request_kwargs["messages"] = self._messages_requiring_tool_call(
                messages
            )
            request_kwargs["tools"] = [
                self._structured_output_tool(output_type)
            ]
            # DeepSeek V4 can reject "required" or a named forced tool while
            # thinking. A strong instruction plus "auto" works in both modes.
            request_kwargs["tool_choice"] = "required"

        max_delay = 60
        delay = 1
        last_error = None
        async with self._semaphore:
            for attempt in range(max_retries):
                try:
                    response = await self._openai_client.chat.completions.create(
                        **request_kwargs
                    )
                    message = response.choices[0].message
                    if output_type is None:
                        content = (message.content or "").strip()
                        if return_reasoning:
                            return content, self._get_reasoning_text(message)
                        return content

                    matching_call = next(
                        (
                            call
                            for call in (message.tool_calls or [])
                            if call.function.name
                            == self._STRUCTURED_OUTPUT_TOOL
                        ),
                        None,
                    )
                    if matching_call is None:
                        raise ValueError(
                            "DeepSeek V4 returned no structured-output tool call"
                        )

                    validated = output_type.model_validate_json(
                        matching_call.function.arguments
                    )
                    content = validated.model_dump_json()
                    if return_reasoning:
                        return content, self._get_reasoning_text(message)
                    return content

                except Exception as exc:
                    last_error = exc
                    print(
                        f"DeepSeek V4 tool request failed "
                        f"(attempt {attempt + 1}/{max_retries}): {exc!r}"
                    )

                if attempt < max_retries - 1:
                    await asyncio.sleep(delay + random.uniform(0, 0.5))
                    delay = min(delay * 2, max_delay)

        print(
            "DeepSeek V4 tool request failed after "
            f"{max_retries} attempts: {last_error!r}"
        )
        if return_reasoning:
            return "", None
        return ""


class GeminiClientWithOutlines(LLMClientWithOutlines):
    """Gemini generateContent client with Pydantic structured outputs.

    Gemini 3.7 Flash cannot turn thinking completely off. For that model,
    ``enable_thinking=False`` selects the lowest supported level (``LOW``),
    while ``True`` selects ``HIGH``.
    """

    def __init__(
        self,
        url: str,
        model_name: str,
        max_concurrent_requests: int = 60,
        request_delay_seconds: float = 0.1,
    ):
        api_key = os.environ.get("GEMINI_API_KEY")
        assert api_key is not None, "GEMINI_API_KEY environment variable not set"
        if request_delay_seconds < 0:
            raise ValueError("request_delay_seconds must be non-negative")
        self.api_key = api_key
        self.url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent"
        )
        
        self._model_name = model_name
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._request_delay_seconds = request_delay_seconds
        self._request_rate_lock = asyncio.Lock()
        self._last_request_started_at = None

    def _is_gemini_37_flash(self) -> bool:
        return self._model_name.startswith("gemini-3.7-flash") or self._model_name.startswith("gemini-3.8-flash")

    async def _wait_for_request_slot(self) -> None:
        """Space request starts across concurrent workers to avoid bursts."""
        async with self._request_rate_lock:
            now = time.perf_counter()
            if self._last_request_started_at is None:
                self._last_request_started_at = now
                return

            elapsed = now - self._last_request_started_at
            remaining = self._request_delay_seconds - elapsed
            if remaining > 0:
                await asyncio.sleep(remaining)
                now = time.perf_counter()
            self._last_request_started_at = now

    def _build_payload(
        self,
        messages: list[dict],
        output_type: Type[BaseModel] | None = None,
        inference_kwargs: dict | None = None,
    ) -> dict:
        assert messages[-1]["role"] != "assistant", (
            "GeminiClientWithOutlines does not support continuing generation "
            "from a previous assistant message"
        )

        payload = {}
        if messages and messages[0]["role"] == "system":
            payload["systemInstruction"] = {
                "role": "system",
                "parts": [{"text": messages[0]["content"]}],
            }
            messages = messages[1:]

        payload["contents"] = [
            {
                "role": "user" if msg["role"] == "user" else "model",
                "parts": [{"text": msg["content"]}],
            }
            for msg in messages
            if msg["role"] != "system"
        ]

        generation_config = {
            "maxOutputTokens": (inference_kwargs or {}).get("max_tokens", 512),
        }

        # Gemini 3.7 Flash no longer supports configurable sampling parameters.
        if not self._is_gemini_37_flash():
            generation_config.update(
                {
                    "temperature": (inference_kwargs or {}).get("temperature", 0.0),
                    "topP": (inference_kwargs or {}).get("top_p", 1.0),
                }
            )

        if output_type is not None:
            schema = output_type.model_json_schema()
            # This client uses models:generateContent. Its structured-output
            # fields remain flat; the newer responseFormat shape belongs to
            # the Interactions API and is rejected here for some schemas.
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseJsonSchema"] = schema

        extra_body = (inference_kwargs or {}).get("extra_body") or {}
        chat_template_kwargs = extra_body.get("chat_template_kwargs", {})
        enable_thinking = bool(
            chat_template_kwargs.get("thinking")
            or chat_template_kwargs.get("enable_thinking")
        )
        if self._is_gemini_37_flash():
            generation_config["thinkingConfig"] = {
                "thinkingLevel": "HIGH" if enable_thinking else "LOW"
            }
        elif extra_body:
            if "gemini-2.5-flash" in self._model_name:
                generation_config["thinkingConfig"] = {
                    "thinkingBudget": -1 if enable_thinking else 0
                }
            else:
                generation_config["thinkingConfig"] = {
                    "thinkingLevel": "HIGH" if enable_thinking else "MINIMAL"
                }

        payload["generationConfig"] = generation_config
        return payload

    async def _request_with_backoff(
        self,
        messages: list[dict],
        output_type: Type[BaseModel] | None = None,
        inference_kwargs: dict | None = None,
        max_retries: int = 4,
        session_id: str | None = None,
        return_reasoning: bool = False,
    ):
        max_delay = 60
        delay = 1
        last_error = None
        transient_statuses = {429, 500, 502, 503, 504}
        payload = self._build_payload(
            messages,
            output_type=output_type,
            inference_kwargs=inference_kwargs,
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        # if session_id:
        #     headers["X-Session-Id"] = session_id

        timeout = aiohttp.ClientTimeout(total=180)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            for attempt in range(max_retries):
                try:
                    await self._wait_for_request_slot()
                    async with session.post(self.url, headers=headers, json=payload) as response:
                        if response.status in transient_statuses:
                            raise aiohttp.ClientError(f"Server busy (HTTP {response.status})")
                        if response.status != 200:
                            error_text = await response.text()
                            raise RuntimeError(
                                f"Gemini request failed with HTTP {response.status}: {error_text}"
                            )
                        response.raise_for_status()
                        data = await response.json()
                        candidates = data.get("candidates") or []
                        candidate = candidates[0] if candidates else {}
                        parts = (candidate.get("content") or {}).get("parts") or []
                        text = "".join(
                            part["text"]
                            for part in parts
                            if isinstance(part.get("text"), str) and not part.get("thought")
                        ).strip()
                        if not text:
                            raise ValueError(
                                "Gemini returned no answer text: "
                                f"model={self._model_name}, "
                                f"finishReason={candidate.get('finishReason')}, "
                                f"promptFeedback={data.get('promptFeedback')}, "
                                f"usageMetadata={data.get('usageMetadata')}"
                            )
                        return text

                except Exception as e:
                    last_error = e
                    print(
                        f"Gemini request failed "
                        f"(attempt {attempt + 1}/{max_retries}): {e!r}"
                    )
                    if isinstance(e, RuntimeError):
                        break

                if attempt < max_retries - 1:
                    sleep_for = delay + random.uniform(0, 0.5)
                    await asyncio.sleep(sleep_for)
                    delay = min(delay * 2, max_delay)

        attempts_made = attempt + 1 if max_retries else 0
        print(
            f"Gemini request failed after {attempts_made} attempt(s): "
            f"{last_error!r}"
        )
        return ""

    async def generate_with_retries(
        self,
        messages: list[dict],
        temperature,
        output_type: Type[BaseModel],
        max_tokens,
        enable_thinking,
        output_context=None,
        session_id: str | None = None,
        parse_manually: bool = False,
        return_reasoning: bool = False,
    ):
        temperatures = (
            [temperature] * 4
            if self._is_gemini_37_flash()
            else [temperature, 0.2, 0.3, 0.5, 0.6]
        )
        for attempt, temperature in enumerate(temperatures, start=1):
            output = ""
            try:
                output = await self.generate(
                    messages,
                    output_type=output_type if not parse_manually else None,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                    session_id=session_id,
                )
                if not parse_manually:
                    if output_context is None:
                        output = output_type.model_validate_json(output)
                    else:
                        output = output_type.model_validate_json(output, context=output_context)
                else:
                    output = output.split("```json", 1)[-1].rsplit("```", 1)[0].strip()
                    if output_context is None:
                        output = output_type.model_validate_json(output)
                    else:
                        output = output_type.model_validate_json(output, context=output_context)

                if return_reasoning:
                    # Compatibility: GeminiClientWithOutlines does not currently expose reasoning text, so return None for that value.
                    return output, None
                return output

            except Exception as exc:
                print(
                    f"Error generating Gemini response "
                    f"(attempt {attempt}/{len(temperatures)}, "
                    f"temperature {temperature}): {exc}"
                )
        print(
            f"Gemini structured response failed after {len(temperatures)} attempts "
            f"for {output_type.__name__}"
        )
        if return_reasoning:
            return None, None
        return None


if __name__ == "__main__":
    import json
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    args = parser.parse_args()

    async def main():
        client = GeminiClientWithOutlines(None, args.model_name)
        messages = [
            {"role": "user", "content": "Write a haiku."}
        ]
        response = await client.generate(messages, output_type=None, enable_thinking=False)
        print("LLM response:", response)

    asyncio.run(main())
