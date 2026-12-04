#!/usr/bin/env python3
"""Research text-watermark detectors behind one interface.

Detects statistical (Layer B) text watermarks using research or vendor
detectors. Every detector implements the same small protocol:

    name: str                 stable identifier (surfaced in /capabilities)
    available() -> bool       configured and usable right now
    detect(text) -> dict      JSON-safe report; never raises

Reports follow the fail-soft contract: a detector that is unconfigured,
times out, or errors returns {"available": False, "error": ...} and can
never block cleaning.

Detectors:

- markllm — research harness (KGW / SynthID schemes) via
  detect_text_watermark.py, activated by MARKLLM_DIR. Same-config-only
  detection; not a vendor oracle.
- gumbel — model-free same-key replay of the keyed-Gumbel (Aaronson EXP)
  scheme (detect_gumbel.py), activated by WATERMARKS_GUMBEL_KEY. Stdlib-only;
  valid only against the same key, tokenizer, and PRF layout used at
  generation (self-hosted engines such as arbi-serve); not a vendor oracle.
- claude-text — placeholder for Anthropic's announced text-watermark
  detection API. Reports unavailable until a public endpoint exists; the
  interface it must implement is already defined here.

Vendor note (Aug 2026): Google retired SynthID text watermarking on the
Generative Language API — API text output is no longer watermarked and
DETECT_TEXT_WATERMARK is rejected on current (3.x) models. The former
gemini-synthid-text detector was removed for this reason; a vendor seam can
be re-added if Google exposes detection again (e.g. via Vertex AI).
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from common import subprocess_creationflags
from detect_gumbel import DEFAULT_THRESHOLD, DEFAULT_WINDOW, detect_text

DEFAULT_MARKLLM_SCHEME = "kgw"
DEFAULT_MARKLLM_TIMEOUT = 600.0


class TextDetector(Protocol):
    name: str

    def available(self) -> bool: ...

    def detect(self, text: str) -> dict[str, Any]: ...


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _worker_port() -> int | None:
    """Loopback port of a resident MarkLLM serve worker (WATERMARKS_MARKLLM_PORT)."""
    raw = os.environ.get("WATERMARKS_MARKLLM_PORT", "").strip()
    if not raw:
        return None
    try:
        port = int(raw)
    except ValueError:
        return None
    return port if 0 < port < 65536 else None


def _detect_via_worker(port: int, text: str, timeout: float) -> dict[str, Any]:
    """One detect request to a resident MarkLLM serve worker over loopback TCP."""
    import socket as _socket

    with _socket.create_connection(("127.0.0.1", port), timeout=timeout) as conn:
        conn.sendall((json.dumps({"op": "detect", "text": text}) + "\n").encode("utf-8"))
        f = conn.makefile("r", encoding="utf-8")
        line = f.readline()
    if not line:
        raise RuntimeError("worker closed without a response")
    try:
        resp = json.loads(line)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"worker emitted non-JSON: {line[:120]!r}") from e
    if not isinstance(resp, dict) or not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "worker detect failed")
    return resp


# ---------------------------------------------------------------------------
# MarkLLM (open-source research harness: KGW / SynthID schemes)
# ---------------------------------------------------------------------------


def _venv_python(upstream: Path) -> Path | None:
    """Prefer the MarkLLM checkout's venv interpreter, if it exists."""
    if os.name == "nt":
        candidate = upstream / ".venv" / "Scripts" / "python.exe"
    else:
        candidate = upstream / ".venv" / "bin" / "python"
    return candidate if candidate.is_file() else None


def _markllm_preexec() -> Callable[[], None] | None:
    """Optional RLIMIT_AS guard for the MarkLLM child; None means "no limit".

    torch/CUDA usually needs large address spaces, so this is opt-in via
    WATERMARKS_MARKLLM_RLIMIT_AS (byte count, hex/octal allowed). POSIX only;
    on Windows preexec_fn must stay None.
    """
    raw = os.environ.get("WATERMARKS_MARKLLM_RLIMIT_AS")
    if not raw or os.name != "posix":
        return None
    try:
        limit = int(raw, 0)
    except ValueError:
        return None

    def _apply() -> None:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    return _apply


class MarkLLMTextDetector:
    """Same-config-only research detection via detect_text_watermark.py.

    Constructor overrides (scheme, upstream_dir, model, timeout) take
    precedence over the environment, so callers such as rewrite_text.py can
    keep CLI flags driving the harness. When the MarkLLM checkout has a
    venv, its interpreter runs the child process; otherwise the current
    interpreter is used (the service image bundles the harness deps).
    """

    name = "markllm"

    def __init__(
        self,
        *,
        scheme: str | None = None,
        upstream_dir: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self._scheme = scheme
        self._upstream_dir = upstream_dir
        self._model = model
        self._timeout = timeout

    def available(self) -> bool:
        upstream = self._upstream_dir or os.environ.get("MARKLLM_DIR", "").strip()
        return bool(upstream)

    def detect(self, text: str) -> dict[str, Any]:
        upstream = self._upstream_dir or os.environ.get("MARKLLM_DIR", "").strip()
        scheme = (
            self._scheme
            or os.environ.get("WATERMARKS_MARKLLM_SCHEME", "")
            or DEFAULT_MARKLLM_SCHEME
        )
        report: dict[str, Any] = {
            "detector": self.name,
            "scheme": scheme,
            "vendor": "open-llm",
            "available": False,
        }
        if not upstream:
            report["error"] = "MARKLLM_DIR not set"
            return report

        timeout = (
            self._timeout
            if self._timeout is not None
            else _env_float("WATERMARKS_MARKLLM_TIMEOUT", DEFAULT_MARKLLM_TIMEOUT)
        )

        # Reuse a resident serve worker (WATERMARKS_MARKLLM_PORT) when one is
        # up — avoids a ~20s torch+model cold start per detect. Falls back to
        # a one-shot subprocess if the worker is unreachable.
        port = _worker_port()
        if port is not None:
            try:
                resp = _detect_via_worker(port, text, timeout)
                return {
                    **report,
                    "available": True,
                    "is_watermarked": bool(resp["is_watermarked"]),
                    "score": resp.get("score"),
                    "threshold": resp.get("threshold"),
                    "note": "detected via resident MarkLLM serve worker",
                }
            except Exception as e:
                report["error"] = f"MarkLLM worker detect failed ({e}); falling back"

        script = Path(__file__).resolve().parent / "detect_text_watermark.py"
        venv_python = _venv_python(Path(upstream).expanduser().resolve())
        python = str(venv_python) if venv_python is not None else sys.executable

        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as f:
            f.write(text)
            tmp = f.name

        cmd = [python, str(script), "detect", tmp, "--scheme", scheme, "--json"]
        if self._model:
            cmd += ["--model", self._model]
        if self._upstream_dir:
            cmd += ["--upstream-dir", str(Path(upstream).expanduser().resolve())]

        try:
            try:
                r = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    preexec_fn=_markllm_preexec(),
                    check=False,
                    creationflags=subprocess_creationflags,
                )
            except subprocess.TimeoutExpired:
                report["error"] = "MarkLLM detection timed out"
                return report
            if r.returncode == 3:
                report["error"] = (r.stderr or "").strip()[:400] or "MarkLLM unavailable"
                return report
            if r.returncode != 0:
                report["error"] = (r.stderr or "").strip()[:400] or f"MarkLLM exit {r.returncode}"
                return report
            try:
                payload = json.loads(r.stdout or "{}")
            except json.JSONDecodeError as e:
                report["error"] = f"bad MarkLLM JSON: {e}"
                return report
        finally:
            with contextlib.suppress(OSError):
                Path(tmp).unlink()

        if not isinstance(payload, dict):
            report["error"] = "bad MarkLLM response"
            return report
        payload["available"] = True
        payload["detector"] = self.name
        payload["note"] = (
            "MarkLLM is a research harness: detection is only valid against the "
            "same scheme config and keys used at generation; not a vendor detector."
        )
        return payload


# ---------------------------------------------------------------------------
# Keyed-Gumbel (Aaronson EXP) — model-free same-key replay
# ---------------------------------------------------------------------------


class GumbelTextDetector:
    """Same-key replay of the keyed-Gumbel (Aaronson EXP) text watermark.

    Model-free: implements the detection arithmetic of the ARBI keyed-Gumbel
    technical report (Sections 2-3) — replay u = PRF(Hash(key, window), token)
    from the text alone and test the Gamma tail — so it needs no GPU, model,
    or logits. Detection is valid only against the SAME key, tokenizer, and
    PRF layout used at generation (self-hosted engines such as arbi-serve);
    it is not a vendor oracle. Key from WATERMARKS_GUMBEL_KEY (env) or the
    constructor override.
    """

    name = "gumbel"
    vendor = "self-hosted"

    def __init__(
        self,
        *,
        key: str | None = None,
        window: int | None = None,
        threshold: float | None = None,
    ) -> None:
        self._key = key
        self._window = window
        self._threshold = threshold

    def _key_env(self) -> str | None:
        if self._key:
            return self._key
        return os.environ.get("WATERMARKS_GUMBEL_KEY", "").strip() or None

    def available(self) -> bool:
        return self._key_env() is not None

    def detect(self, text: str) -> dict[str, Any]:
        key = self._key_env()
        report: dict[str, Any] = {
            "detector": self.name,
            "scheme": "exp",
            "vendor": self.vendor,
            "available": False,
        }
        if key is None:
            report["error"] = "WATERMARKS_GUMBEL_KEY not set"
            return report
        try:
            payload = detect_text(
                text,
                key,
                window=self._window or DEFAULT_WINDOW,
                threshold=self._threshold or DEFAULT_THRESHOLD,
            )
        except Exception as e:  # fail-soft contract: never raise
            report["error"] = f"keyed-Gumbel detection failed: {e}"
            return report
        payload["detector"] = self.name
        payload["note"] = (
            "same-key replay of the keyed-Gumbel (Aaronson EXP) watermark: valid "
            "only with the same key, tokenizer, and PRF layout used at generation; "
            "not a vendor detector."
        )
        return payload


# ---------------------------------------------------------------------------
# Claude (Anthropic) — announced detector API, not yet public
# ---------------------------------------------------------------------------


class ClaudeTextDetector:
    """Placeholder for Anthropic's announced text-watermark detection API.

    Anthropic has announced a watermark detection API for Claude-generated
    text; no public endpoint exists yet. When it ships, set
    WATERMARKS_CLAUDE_API_KEY, flip available() to check it, and fill in
    detect() against the documented endpoint.
    """

    name = "claude-text"
    vendor = "anthropic"

    def available(self) -> bool:
        return False

    def detect(self, text: str) -> dict[str, Any]:
        return {
            "detector": self.name,
            "vendor": self.vendor,
            "available": False,
            "error": (
                "Anthropic has announced a text-watermark detection API for "
                "Claude; no public endpoint is available yet. When it ships, "
                "set WATERMARKS_CLAUDE_API_KEY and implement ClaudeTextDetector."
            ),
        }


# ---------------------------------------------------------------------------
# GPTZero AI-writing detector (hosted API; key stays server-side)
# ---------------------------------------------------------------------------


class GPTZeroTextDetector:
    """AI-writing probability via GPTZero's hosted multilingual API.

    This is a paid/credit-metered third-party API. It is intentionally invoked
    only by the interactive /detect endpoint, not by rewrite/clean pipelines.
    GPTZero documents automatic language detection and multilingual routing
    for non-English text; it does not publish a validated Azerbaijani-specific
    accuracy figure, so callers must not treat the result as proof of authorship.
    """

    name = "gptzero"
    endpoint = "https://api.gptzero.me/v2/predict/text"
    timeout = 60.0
    max_chars = 150_000

    def available(self) -> bool:
        return bool(os.environ.get("GPTZERO_API_KEY", "").strip())

    def detect(self, text: str) -> dict[str, Any]:
        report: dict[str, Any] = {
            "detector": self.name,
            "vendor": "GPTZero",
            "available": False,
            "method": "hosted multilingual AI-text classification API",
        }
        key = os.environ.get("GPTZERO_API_KEY", "").strip()
        if not key:
            report["error"] = "GPTZERO_API_KEY is not configured on the server"
            return report
        text = text.strip()
        if not text:
            report["error"] = "no text supplied"
            return report
        if len(text) > self.max_chars:
            report["error"] = (
                f"text is longer than the API plan limit ({self.max_chars:,} characters); "
                "split the document and scan its parts separately"
            )
            return report

        payload = json.dumps({"document": text}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={"Content-Type": "application/json", "x-api-key": key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Never include request headers or the API key in error output.
            try:
                detail = exc.read(1200).decode("utf-8", errors="replace")
                detail_obj = json.loads(detail)
                detail = str(detail_obj.get("error") or detail_obj.get("message") or detail)
            except Exception:
                detail = ""
            report["error"] = f"GPTZero API returned HTTP {exc.code}"
            if detail:
                report["provider_message"] = detail[:500]
            return report
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            report["error"] = f"GPTZero API connection failed: {exc.__class__.__name__}"
            return report
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            report["error"] = f"GPTZero returned an invalid response: {exc.__class__.__name__}"
            return report

        documents = result.get("documents") if isinstance(result, dict) else None
        if not isinstance(documents, list) or not documents or not isinstance(documents[0], dict):
            report["error"] = "GPTZero response did not contain a document result"
            return report
        document = documents[0]
        report.update({
            "available": True,
            "predicted_class": document.get("predicted_class"),
            "class_probabilities": document.get("class_probabilities"),
            "confidence_category": document.get("confidence_category"),
            "result_message": document.get("result_message"),
            "model_version": result.get("version"),
            "note": (
                "Statistical screening only, not proof of authorship. GPTZero routes "
                "non-English text to its multilingual model; Azerbaijani-specific "
                "validation is not publicly documented."
            ),
        })
        # Include optional sentence/paragraph fields only when the provider returns them.
        optional_fields = (
            "sentences",
            "paragraphs",
            "average_generated_prob",
            "completely_generated_prob",
        )
        for field in optional_fields:
            if field in document:
                report[field] = document[field]
        return report


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def all_detectors(
    markllm: MarkLLMTextDetector | None = None,
    *,
    include_markllm: bool = True,
    gumbel: GumbelTextDetector | None = None,
    include_gumbel: bool = True,
) -> list[TextDetector]:
    detectors: list[TextDetector] = []
    if include_markllm:
        detectors.append(markllm or MarkLLMTextDetector())
    if include_gumbel:
        detectors.append(gumbel or GumbelTextDetector())
    detectors.append(ClaudeTextDetector())
    return detectors


def detector_status() -> dict[str, bool]:
    """Configured/usable status per detector (for /capabilities)."""
    return {d.name: d.available() for d in all_detectors()}


def run_all_text_detectors(
    text: str,
    *,
    markllm: MarkLLMTextDetector | None = None,
    include_markllm: bool = True,
    gumbel: GumbelTextDetector | None = None,
    include_gumbel: bool = True,
) -> list[dict[str, Any]]:
    """Run every detector (including unavailable ones, with reasons).

    markllm injects a caller-parameterized MarkLLM detector (e.g. one
    driven by rewrite_text.py CLI flags); pass include_markllm=False to
    exclude the MarkLLM harness entirely. Same for gumbel.
    """
    return [
        d.detect(text)
        for d in all_detectors(
            markllm,
            include_markllm=include_markllm,
            gumbel=gumbel,
            include_gumbel=include_gumbel,
        )
    ]


def run_text_detectors(
    text: str,
    *,
    markllm: MarkLLMTextDetector | None = None,
    include_markllm: bool = True,
    gumbel: GumbelTextDetector | None = None,
    include_gumbel: bool = True,
) -> list[dict[str, Any]]:
    """Run only the detectors that are configured and usable."""
    return [
        d.detect(text)
        for d in all_detectors(
            markllm,
            include_markllm=include_markllm,
            gumbel=gumbel,
            include_gumbel=include_gumbel,
        )
        if d.available()
    ]
