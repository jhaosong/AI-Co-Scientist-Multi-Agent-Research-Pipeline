"""
Base LLM Client for AI Co-Scientist System
Handles API communication with zhizengzeng.com

Updated: Added async methods (achat_completion, asimple_query)
to support asyncio.gather parallelization in the main system.
Existing sync methods are fully preserved — no breaking changes.
"""

import requests
import asyncio
import time
import json
import re
import inspect
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any
from config.api_config import APIConfig

# Optional: aiohttp for true async HTTP (falls back to run_in_executor)
try:
    import aiohttp
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False


class LLMClient:
    """Client for interacting with the LLM API (sync + async)"""

    def __init__(self,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None):
        """
        Initialize LLM client

        Args:
            api_key: API key (default from config)
            base_url: Base URL (default from config)
            model: Model name (default from config)
        """
        self.api_key = api_key or APIConfig.API_KEY
        self.base_url = base_url or APIConfig.BASE_URL
        self.model = model or APIConfig.MODEL
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate basic runtime config without exposing secrets."""
        if not self.base_url:
            raise ValueError("AICOSCIENTIST_BASE_URL is empty.")
        if not self.model:
            raise ValueError("AICOSCIENTIST_MODEL is empty.")

    @staticmethod
    def _is_bio_safety_block(error_text: str) -> bool:
        """Detect OpenAI-style biology safety invalid prompt errors."""
        text = (error_text or "").lower()
        return (
            "invalid prompt" in text
            and "limited access" in text
            and "biology" in text
        )

    @staticmethod
    def _collect_safety_trigger_markers(
        messages: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """Heuristically mark likely trigger phrases in outgoing messages."""
        patterns = [
            r"step[- ]by[- ]step",
            r"simulate this step",
            r"experimental protocol",
            r"how to test .* experimentally",
            r"dosage|concentration|incubation|culture conditions",
        ]
        matched_patterns = []
        matched_snippets = []
        for msg in messages:
            content = msg.get("content", "")
            for pattern in patterns:
                m = re.search(pattern, content, flags=re.IGNORECASE | re.DOTALL)
                if not m:
                    continue
                if pattern not in matched_patterns:
                    matched_patterns.append(pattern)
                span_start = max(0, m.start() - 40)
                span_end = min(len(content), m.end() + 40)
                snippet = content[span_start:span_end].replace("\n", " ")
                if snippet not in matched_snippets:
                    matched_snippets.append(snippet[:200])
        return {
            "patterns": matched_patterns,
            "snippets": matched_snippets[:8],
        }

    @staticmethod
    def _detect_callsite() -> str:
        """Best-effort caller location outside llm_client.py."""
        try:
            for frame in inspect.stack()[2:12]:
                file_name = frame.filename.replace("\\", "/")
                if file_name.endswith("/utils/llm_client.py"):
                    continue
                return f"{Path(file_name).name}:{frame.lineno}::{frame.function}"
        except Exception:
            pass
        return "unknown"

    @staticmethod
    def _log_bio_safety_block(error_text: str,
                              messages: List[Dict[str, str]],
                              callsite: str) -> None:
        """Persist one concise diagnostic record for blocked prompts."""
        try:
            marker_info = LLMClient._collect_safety_trigger_markers(messages)
            payload = {
                "ts": datetime.utcnow().isoformat() + "Z",
                "callsite": callsite,
                "matched_patterns": marker_info.get("patterns", []),
                "matched_snippets": marker_info.get("snippets", []),
                "error_excerpt": (error_text or "")[:300],
            }
            out_dir = Path("outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / "safety_block_diagnostics.jsonl"
            with out_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=True) + "\n")
            print(f"    [SAFETY] Blocked by upstream model policy at {callsite}")
            if payload["matched_patterns"]:
                print(f"    [SAFETY] Possible trigger patterns: {payload['matched_patterns']}")
        except Exception:
            return

    # =========================================================================
    # Synchronous methods (unchanged)
    # =========================================================================

    def chat_completion(self,
                        messages: List[Dict[str, str]],
                        temperature: float = APIConfig.DEFAULT_TEMPERATURE,
                        max_tokens: int = APIConfig.DEFAULT_MAX_TOKENS,
                        top_p: float = APIConfig.DEFAULT_TOP_P,
                        stream: bool = False,
                        timeout: int = 120) -> Dict[str, Any]:
        """
        Send chat completion request with improved error handling

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            stream: Whether to stream the response
            timeout: Request timeout in seconds

        Returns:
            Response dict from API
        """
        if not self.api_key:
            raise ValueError(
                "AICOSCIENTIST_API_KEY is not set. Export it in your shell before running."
            )
        url = f"{self.base_url}chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "stream": stream
        }
        for attempt in range(APIConfig.MAX_RETRIES):
            try:
                print(f"    [API] Attempt {attempt + 1}/{APIConfig.MAX_RETRIES}...",
                      end=' ', flush=True)
                response = requests.post(url, headers=headers, json=payload, timeout=timeout)
                response.raise_for_status()
                print("✓")
                return response.json()

            except requests.exceptions.Timeout:
                print(f"✗ TIMEOUT ({timeout}s)")
                if attempt < APIConfig.MAX_RETRIES - 1:
                    wait = APIConfig.RETRY_DELAY * (2 ** attempt)
                    print(f"    [RETRY] Waiting {wait}s before retry...")
                    time.sleep(wait)
                    continue
                raise Exception(f"Request timeout after {APIConfig.MAX_RETRIES} attempts")

            except requests.exceptions.HTTPError as e:
                print(f"✗ HTTP {e.response.status_code}")
                error_detail = e.response.text[:200] if hasattr(e.response, 'text') else str(e)
                print(f"    [ERROR] {error_detail}")
                if e.response.status_code == 400 and self._is_bio_safety_block(
                    getattr(e.response, "text", "")
                ):
                    self._log_bio_safety_block(
                        error_text=getattr(e.response, "text", ""),
                        messages=payload.get("messages", []),
                        callsite=self._detect_callsite(),
                    )
                if attempt < APIConfig.MAX_RETRIES - 1 and e.response.status_code in [429, 500, 502, 503, 504]:
                    wait = APIConfig.RETRY_DELAY * (2 ** attempt)
                    print(f"    [RETRY] Waiting {wait}s...")
                    time.sleep(wait)
                    continue
                raise

            except requests.exceptions.ConnectionError as e:
                print(f"✗ CONNECTION ERROR")
                print(f"    [ERROR] {str(e)[:100]}")
                if attempt < APIConfig.MAX_RETRIES - 1:
                    wait = APIConfig.RETRY_DELAY * (2 ** attempt)
                    print(f"    [RETRY] Waiting {wait}s...")
                    time.sleep(wait)
                    continue
                raise

            except requests.exceptions.RequestException as e:
                print(f"✗ REQUEST ERROR")
                print(f"    [ERROR] {str(e)[:100]}")
                if attempt < APIConfig.MAX_RETRIES - 1:
                    wait = APIConfig.RETRY_DELAY * (attempt + 1)
                    print(f"    [RETRY] Waiting {wait}s...")
                    time.sleep(wait)
                    continue
                raise Exception(
                    f"API request failed after {APIConfig.MAX_RETRIES} attempts: {str(e)}"
                )

            except KeyboardInterrupt:
                print("\n✗ INTERRUPTED BY USER")
                raise

            except Exception as e:
                print(f"✗ UNEXPECTED ERROR")
                print(f"    [ERROR] {str(e)[:100]}")
                raise

        raise Exception(f"Max retries ({APIConfig.MAX_RETRIES}) exceeded")

    def get_response_content(self, response: Dict[str, Any]) -> str:
        """Extract content from API response"""
        try:
            return response['choices'][0]['message']['content']
        except (KeyError, IndexError) as e:
            raise Exception(f"Failed to extract content from response: {str(e)}")

    def simple_query(self,
                     prompt: str,
                     system_message: Optional[str] = None,
                     temperature: float = APIConfig.DEFAULT_TEMPERATURE,
                     max_tokens: int = APIConfig.DEFAULT_MAX_TOKENS) -> str:
        """
        Simple query with single user message

        Args:
            prompt: User prompt
            system_message: Optional system message
            temperature: Sampling temperature
            max_tokens: Maximum tokens

        Returns:
            Response content string
        """
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        response = self.chat_completion(messages, temperature=temperature, max_tokens=max_tokens)
        return self.get_response_content(response)

    # =========================================================================
    # Async methods (NEW)
    # =========================================================================

    async def achat_completion(self,
                               messages: List[Dict[str, str]],
                               temperature: float = APIConfig.DEFAULT_TEMPERATURE,
                               max_tokens: int = APIConfig.DEFAULT_MAX_TOKENS,
                               top_p: float = APIConfig.DEFAULT_TOP_P,
                               timeout: int = 120) -> Dict[str, Any]:
        """
        Async version of chat_completion.

        If aiohttp is installed, uses true async HTTP.
        Otherwise, wraps the sync method with run_in_executor.

        Args & Returns: same as chat_completion
        """
        if AIOHTTP_AVAILABLE:
            return await self._achat_aiohttp(
                messages, temperature, max_tokens, top_p, timeout
            )
        else:
            # Fallback: run sync method in thread pool
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None,
                lambda: self.chat_completion(
                    messages, temperature, max_tokens, top_p, False, timeout
                )
            )

    async def _achat_aiohttp(self,
                              messages: List[Dict[str, str]],
                              temperature: float,
                              max_tokens: int,
                              top_p: float,
                              timeout: int) -> Dict[str, Any]:
        """True async implementation using aiohttp"""
        url = f"{self.base_url}chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "stream": False
        }
        for attempt in range(APIConfig.MAX_RETRIES):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        url, headers=headers, json=payload,
                        timeout=aiohttp.ClientTimeout(total=timeout)
                    ) as response:
                        if response.status >= 400:
                            body = await response.text()
                            if response.status == 400 and self._is_bio_safety_block(body):
                                self._log_bio_safety_block(
                                    error_text=body,
                                    messages=payload.get("messages", []),
                                    callsite=self._detect_callsite(),
                                )
                            response.raise_for_status()
                        return await response.json()

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(f"    [ASYNC API] Attempt {attempt+1} failed: {str(e)[:80]}")
                if attempt < APIConfig.MAX_RETRIES - 1:
                    wait = APIConfig.RETRY_DELAY * (2 ** attempt)
                    await asyncio.sleep(wait)
                    continue
                raise Exception(
                    f"Async API request failed after {APIConfig.MAX_RETRIES} attempts"
                )

        raise Exception(f"Max retries ({APIConfig.MAX_RETRIES}) exceeded (async)")

    async def asimple_query(self,
                            prompt: str,
                            system_message: Optional[str] = None,
                            temperature: float = APIConfig.DEFAULT_TEMPERATURE,
                            max_tokens: int = APIConfig.DEFAULT_MAX_TOKENS) -> str:
        """
        Async version of simple_query.

        Args & Returns: same as simple_query
        """
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        response = await self.achat_completion(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        return self.get_response_content(response)
