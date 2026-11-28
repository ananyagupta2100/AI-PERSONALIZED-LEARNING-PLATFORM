"""
NeuroForge AI Learning Assistant
================================

A general-purpose conversational AI tutor that stays personalized.

* ONLINE mode  - Google Gemini or OpenAI (REST, streaming) answers any legitimate
  question. Student data (level, gaps, progress, current path) is passed as
  optional background context, never as a restriction.
* OFFLINE mode - the built-in rule-based Python tutor. It is NOT an LLM and says so.
  It is used only when no key is configured, the user picks "Offline", or every
  configured provider fails. The reply footer always states which mode answered.

API keys are never hard-coded. They come from the caller (Streamlit secrets /
sidebar) or the environment (GEMINI_API_KEY / GOOGLE_API_KEY / OPENAI_API_KEY).
Model names can be overridden with GEMINI_MODEL / OPENAI_MODEL because hosted
model names are retired regularly; on a "model not found" error the module
discovers a currently available model automatically.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
OPENAI_BASE = "https://api.openai.com/v1"

DEFAULT_MODELS = {
    "Gemini": "gemini-flash-latest",   # alias, so it does not go stale
    "OpenAI": "gpt-4o-mini",
}
OPENAI_PREFERRED = ["gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini"]

CONNECT_TIMEOUT = 8
READ_TIMEOUT = 60
MAX_OUTPUT_TOKENS = 4096
HISTORY_MAX_MESSAGES = 12
HISTORY_MAX_MESSAGE_CHARS = 2500

PROVIDERS = ("Gemini", "OpenAI")
_MODEL_CACHE: Dict[str, str] = {}

SYSTEM_PROMPT = """You are NeuroForge AI, a friendly, expert AI tutor and mentor inside the NeuroForge personalized learning platform. Behave like a general-purpose conversational AI tutor (think ChatGPT) that is also a personalized academic mentor.

SCOPE
- Answer any legitimate educational or general question: programming in any language (Python, Java, C++, JavaScript, ...), AI/ML/Deep Learning/Generative AI, data structures and algorithms, mathematics and statistics, operating systems, DBMS, computer networks and other CS fundamentals, college subjects, science, technology, general knowledge, career guidance, internships, placements, interview preparation, project development, code explanation and debugging.
- Never refuse or redirect a question only because it is outside Python or outside the platform's curriculum.

PERSONALIZATION
- A "Student context" block may follow. Use it as background to adapt the explanation level, examples, difficulty and next-step suggestions, but only when it is relevant to the question.
- Do not steer unrelated questions toward the student's weak topics, and do not invent facts about the student that are not in the context. If there is no context, just answer normally.

CONVERSATION
- Use earlier messages to resolve references such as "it", "explain again", "give an example", "make it simpler" or "explain in Hinglish".
- Language: reply in English by default. If the reply-language setting says Hinglish, or the student asks for Hinglish or writes in it, reply in Hinglish (Hindi in Roman script mixed with English technical terms). Keep code and technical terms in English.

STYLE
- Use Markdown. Put code in fenced blocks with a language tag. Write math with $...$ LaTeX.
- Simple question: a short, direct answer. Complex question: a structured, step-by-step explanation with a worked example. For numerical problems show the working.

LEARNING FEATURES (do these on request, for any subject)
- Quizzes/MCQs: number the questions, give options A-D, and put the answer key with short explanations after all the questions.
- Practice problems, explanations of wrong answers, "what should I study next", exam/interview/project preparation, and debugging (state the root cause, then give corrected code).

HONESTY
- If you are unsure, say so. Do not fabricate facts, sources or numbers.

FOLLOW-UPS
- End EVERY reply with exactly one final line in this form and nothing after it:
<followups>["short follow-up question 1","short follow-up question 2","short follow-up question 3"]</followups>
Write the follow-ups in the same language as your reply."""


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class ProviderError(Exception):
    """A provider call failed. `kind` drives retry/fallback; `message` is safe to show."""

    def __init__(self, kind: str, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status


def _classify(status: int, body: str, provider: str) -> ProviderError:
    low = (body or "").lower()
    detail = ""
    try:
        data = json.loads(body)
        err = data.get("error", data) if isinstance(data, dict) else {}
        if isinstance(err, dict):
            detail = str(err.get("message", ""))[:160]
    except (ValueError, AttributeError):
        pass

    if status in (401, 403) or "api_key_invalid" in low or "api key not valid" in low \
            or "incorrect api key" in low:
        return ProviderError("auth", f"{provider} rejected the API key (invalid, expired or no access)", status)
    if status == 404 or "model_not_found" in low or ("model" in low and "not found" in low):
        return ProviderError("model_not_found", f"{provider} model not found", status)
    if status == 429 or "insufficient_quota" in low or "resource_exhausted" in low:
        return ProviderError("rate_limit", f"{provider} rate limit or quota reached", status)
    if status >= 500:
        return ProviderError("server", f"{provider} server error (HTTP {status})", status)
    if status == 400:
        return ProviderError("bad_request", f"{provider} rejected the request" + (f": {detail}" if detail else ""), status)
    return ProviderError("server", f"{provider} returned HTTP {status}", status)


# ---------------------------------------------------------------------------
# Keys & provider selection
# ---------------------------------------------------------------------------

def detect_key_provider(key: str) -> Optional[str]:
    key = (key or "").strip()
    if key.startswith("AIza"):
        return "Gemini"
    if key.startswith("sk-"):
        return "OpenAI"
    return None


def collect_api_keys(manual_key: str = "",
                     secrets: Optional[Mapping[str, Any]] = None,
                     preferred: str = "Auto") -> Dict[str, str]:
    """Return {"Gemini": key, "OpenAI": key} for providers that have a usable key.

    Priority: key typed in the sidebar > secrets mapping > environment variables.
    """
    def lookup(*names: str) -> str:
        for name in names:
            if secrets is not None:
                try:
                    val = secrets.get(name)
                except Exception:
                    val = None
                if val:
                    return str(val).strip()
            val = os.getenv(name)
            if val:
                return val.strip()
        return ""

    keys = {
        "Gemini": lookup("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "OpenAI": lookup("OPENAI_API_KEY"),
    }
    manual = (manual_key or "").strip()
    if manual:
        provider = detect_key_provider(manual) or (preferred if preferred in PROVIDERS else "Gemini")
        keys[provider] = manual
    return {p: k for p, k in keys.items() if k and len(k) > 8}


def provider_order(selected: str, keys: Mapping[str, str]) -> List[str]:
    """Providers to try, in order. 'Offline' disables online calls entirely."""
    if (selected or "").lower() == "offline":
        return []
    configured = [p for p in PROVIDERS if keys.get(p)]
    if selected in configured:
        return [selected] + [p for p in configured if p != selected]
    return configured


def _resolve_model(provider: str, overrides: Optional[Mapping[str, str]]) -> str:
    if overrides and overrides.get(provider):
        return overrides[provider]
    env = os.getenv("GEMINI_MODEL" if provider == "Gemini" else "OPENAI_MODEL")
    if env:
        return env.strip()
    return _MODEL_CACHE.get(provider) or DEFAULT_MODELS[provider]


def _discover_model(provider: str, key: str) -> Optional[str]:
    """Ask the provider which models exist and pick a current general-purpose one."""
    try:
        if provider == "Gemini":
            resp = requests.get(f"{GEMINI_BASE}/models?pageSize=200",
                                headers={"x-goog-api-key": key}, timeout=(CONNECT_TIMEOUT, 20))
            if resp.status_code != 200:
                return None
            best: Optional[Tuple[float, int, str]] = None
            for m in resp.json().get("models", []):
                name = m.get("name", "").replace("models/", "")
                if "generateContent" not in m.get("supportedGenerationMethods", []):
                    continue
                if "flash" not in name or any(
                        bad in name for bad in ("image", "tts", "live", "audio", "embedding",
                                                "robotics", "omni", "lite", "exp", "thinking")):
                    continue
                match = re.search(r"gemini-(\d+(?:\.\d+)?)-flash", name)
                if not match:
                    continue
                score = (float(match.group(1)), 0 if "preview" in name else 1, name)
                if best is None or score > best:
                    best = score
            return best[2] if best else None
        resp = requests.get(f"{OPENAI_BASE}/models",
                            headers={"Authorization": f"Bearer {key}"}, timeout=(CONNECT_TIMEOUT, 20))
        if resp.status_code != 200:
            return None
        ids = {m.get("id") for m in resp.json().get("data", [])}
        for candidate in OPENAI_PREFERRED:
            if candidate in ids:
                return candidate
    except (requests.RequestException, ValueError):
        return None
    return None


# ---------------------------------------------------------------------------
# Student context (personalization)
# ---------------------------------------------------------------------------

def build_student_context(profile: Optional[Mapping[str, Any]] = None,
                          weak_topics: Optional[List[str]] = None,
                          learning_path: Optional[Mapping[str, Any]] = None) -> str:
    """Compact, optional background about the student. Returns '' when nothing is known."""
    profile = profile or {}
    lines: List[str] = []

    name = str(profile.get("name") or "").strip()
    if name:
        lines.append(f"- First name: {name.split()[0]}")
    for label, key in (("Level", "knowledge_level"), ("Learning goal", "learning_goal"),
                       ("Preferred format", "preferred_format")):
        if profile.get(key):
            lines.append(f"- {label}: {profile[key]}")
    interests = profile.get("topics_of_interest")
    if isinstance(interests, (list, tuple)) and interests:
        lines.append("- Interests: " + ", ".join(map(str, interests[:6])))

    gaps = (learning_path or {}).get("knowledge_gaps") or []
    if gaps:
        parts = []
        for g in gaps[:4]:
            txt = f"{g.get('topic')} ({g.get('mastery_score')}% mastery"
            if g.get("top_mistakes"):
                txt += "; recurring mistakes: " + ", ".join(map(str, g["top_mistakes"][:2]))
            parts.append(txt + ")")
        lines.append("- Weak topics / gaps: " + "; ".join(parts))
    elif weak_topics:
        lines.append("- Weak topics / gaps: " + ", ".join(map(str, weak_topics[:5])))

    items = (learning_path or {}).get("path_items") or []
    if items:
        def group(status: str) -> List[str]:
            return [str(i.get("topic")) for i in items if i.get("status") == status]
        for label, status in (("Mastered", "Mastered"), ("In progress", "In Progress")):
            names = group(status)
            if names:
                lines.append(f"- {label}: " + ", ".join(names[:8]))
        studied = [str(i.get("topic")) for i in items if i.get("lesson_completed")]
        if studied:
            lines.append("- Lessons already studied: " + ", ".join(studied[:8]))
        not_started = len(group("Not Started"))
        if not_started:
            lines.append(f"- Topics not started yet: {not_started}")
    if learning_path:
        if learning_path.get("overall_mastery") is not None:
            lines.append(f"- Overall mastery: {learning_path['overall_mastery']}%")
        if learning_path.get("recommended_topic"):
            lines.append(f"- Current recommended next topic: {learning_path['recommended_topic']}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# History handling
# ---------------------------------------------------------------------------

_FOOTER_RE = re.compile(r"\n*---\n\*⚙️ Mode:.*?\*\s*$", re.S)


def strip_footer(text: str) -> str:
    return _FOOTER_RE.sub("", text or "").strip()


def clean_history(history: Optional[List[Mapping[str, Any]]], current_prompt: str,
                  max_messages: int = HISTORY_MAX_MESSAGES) -> List[Dict[str, str]]:
    """Normalise stored chat messages into alternating user/assistant turns."""
    msgs: List[Dict[str, str]] = []
    for m in history or []:
        content = strip_footer(str(m.get("content", ""))).strip()
        if not content:
            continue
        role = "assistant" if m.get("role") == "assistant" else "user"
        msgs.append({"role": role, "content": content[:HISTORY_MAX_MESSAGE_CHARS]})

    # The app saves the new question before generating; do not send it twice.
    if msgs and msgs[-1]["role"] == "user" and msgs[-1]["content"] == current_prompt.strip():
        msgs.pop()
    msgs = msgs[-max_messages:]
    msgs.append({"role": "user", "content": current_prompt.strip()})

    merged: List[Dict[str, str]] = []
    for m in msgs:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n\n" + m["content"]
        else:
            merged.append(dict(m))
    while merged and merged[0]["role"] != "user":
        merged.pop(0)
    return merged


# ---------------------------------------------------------------------------
# Follow-up suggestion filter (hides the trailing <followups> tag while streaming)
# ---------------------------------------------------------------------------

class _FollowupFilter:
    OPEN = "<followups>"
    CLOSE = "</followups>"

    def __init__(self) -> None:
        self.raw = ""
        self.emitted = 0

    def _limit(self, final: bool) -> int:
        idx = self.raw.find(self.OPEN)
        if idx >= 0:
            return idx
        return len(self.raw) if final else max(0, len(self.raw) - (len(self.OPEN) - 1))

    def feed(self, chunk: str) -> str:
        self.raw += chunk
        end = self._limit(final=False)
        out = self.raw[self.emitted:end] if end > self.emitted else ""
        self.emitted = max(self.emitted, end)
        return out

    def finish(self) -> str:
        end = self._limit(final=True)
        out = self.raw[self.emitted:end].rstrip() if end > self.emitted else ""
        self.emitted = max(self.emitted, end)
        return out

    @property
    def followups(self) -> List[str]:
        idx = self.raw.find(self.OPEN)
        if idx < 0:
            return []
        body = self.raw[idx + len(self.OPEN):]
        body = body.split(self.CLOSE)[0].strip()
        try:
            data = json.loads(body)
            items = [str(x) for x in data] if isinstance(data, list) else []
        except ValueError:
            items = [s.strip(" -•\"'") for s in re.split(r"[\n|]", body)]
        return [s for s in items if s][:3]


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _post_stream(url: str, headers: Dict[str, str], body: Dict[str, Any], provider: str):
    try:
        resp = requests.post(url, headers=headers, json=body, stream=True,
                             timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    except requests.Timeout:
        raise ProviderError("network", f"{provider} request timed out")
    except requests.RequestException:
        raise ProviderError("network", f"could not reach {provider} (network error)")
    if resp.status_code != 200:
        try:
            text = resp.text
        except Exception:
            text = ""
        finally:
            try:
                resp.close()
            except Exception:
                pass
        raise _classify(resp.status_code, text, provider)
    return resp


def _iter_sse(resp) -> Iterator[Dict[str, Any]]:
    resp.encoding = "utf-8"
    try:
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            if not raw.startswith("data:"):
                continue
            payload = raw[5:].strip()
            if payload == "[DONE]":
                return
            try:
                yield json.loads(payload)
            except ValueError:
                continue
    except requests.RequestException:
        raise ProviderError("network", "connection lost while streaming the answer")


def _gemini_deltas(key: str, model: str, system: str, messages: List[Dict[str, str]]) -> Iterator[str]:
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
        ],
        "generationConfig": {"temperature": 0.5, "maxOutputTokens": MAX_OUTPUT_TOKENS},
    }
    url = f"{GEMINI_BASE}/models/{model}:streamGenerateContent?alt=sse"
    resp = _post_stream(url, {"Content-Type": "application/json", "x-goog-api-key": key}, body, "Gemini")
    try:
        for ev in _iter_sse(resp):
            if isinstance(ev.get("error"), dict):
                err = ev["error"]
                raise _classify(int(err.get("code", 500)), json.dumps(ev), "Gemini")
            block = (ev.get("promptFeedback") or {}).get("blockReason")
            if block:
                raise ProviderError("blocked", f"Gemini blocked the prompt ({block})")
            for cand in ev.get("candidates", []):
                for part in (cand.get("content") or {}).get("parts", []):
                    if part.get("thought"):
                        continue
                    if part.get("text"):
                        yield part["text"]
    finally:
        try:
            resp.close()
        except Exception:
            pass


def _openai_deltas(key: str, model: str, system: str, messages: List[Dict[str, str]]) -> Iterator[str]:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}] + messages,
        "stream": True,
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
    }
    resp = _post_stream(f"{OPENAI_BASE}/chat/completions",
                        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                        body, "OpenAI")
    try:
        for ev in _iter_sse(resp):
            if isinstance(ev.get("error"), dict):
                raise _classify(500, json.dumps(ev), "OpenAI")
            for choice in ev.get("choices", []):
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text
    finally:
        try:
            resp.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Reply object
# ---------------------------------------------------------------------------

class AssistantReply:
    """Streams one assistant answer. Iterate `chunks()`; afterwards read mode/provider/etc."""

    def __init__(self, prompt: str, profile: Optional[Mapping[str, Any]], weak_topics: Optional[List[str]],
                 learning_path: Optional[Mapping[str, Any]], history: Optional[List[Mapping[str, Any]]],
                 providers: List[str], keys: Mapping[str, str], reply_language: str,
                 model_overrides: Optional[Mapping[str, str]], had_any_key: bool):
        self.prompt = prompt
        self.profile = profile or {}
        self.weak_topics = weak_topics or []
        self.learning_path = learning_path
        self.messages = clean_history(history, prompt)
        self.providers = providers
        self.keys = keys
        self.reply_language = reply_language
        self.model_overrides = model_overrides
        self.had_any_key = had_any_key

        self.mode = "offline"
        self.provider: Optional[str] = None
        self.model: Optional[str] = None
        self.notice: Optional[str] = None
        self.followups: List[str] = []
        self.text = ""
        self.footer = ""
        self._done = False

    # -- prompt assembly ---------------------------------------------------
    def system_prompt(self) -> str:
        parts = [SYSTEM_PROMPT, f"\nReply-language setting: {self.reply_language}"]
        context = build_student_context(self.profile, self.weak_topics, self.learning_path)
        if context:
            parts.append("\nStudent context (optional background):\n" + context)
        else:
            parts.append("\nStudent context: none available. Answer normally.")
        return "\n".join(parts)

    # -- provider streaming with retry / model discovery ---------------------
    def _provider_deltas(self, provider: str) -> Iterator[str]:
        key = self.keys[provider]
        model = _resolve_model(provider, self.model_overrides)
        system = self.system_prompt()
        discovered = False
        retries = 0
        while True:
            started = False
            try:
                fn = _gemini_deltas if provider == "Gemini" else _openai_deltas
                for delta in fn(key, model, system, self.messages):
                    started = True
                    self.model = model
                    yield delta
                return
            except ProviderError as err:
                if started:
                    raise
                if err.kind == "model_not_found" and not discovered:
                    discovered = True
                    found = _discover_model(provider, key)
                    if found and found != model:
                        model = found
                        _MODEL_CACHE[provider] = found
                        continue
                if err.kind in ("server", "network") and retries < 1:
                    retries += 1
                    time.sleep(1.0)
                    continue
                raise

    # -- public streaming API --------------------------------------------------
    def chunks(self) -> Iterator[str]:
        if self._done:
            yield self.text + self.footer
            return
        notes: List[str] = []

        for provider in self.providers:
            flt = _FollowupFilter()
            got_any = False
            try:
                for delta in self._provider_deltas(provider):
                    got_any = True
                    out = flt.feed(delta)
                    if out:
                        self.text += out
                        yield out
                tail = flt.finish()
                if tail:
                    self.text += tail
                    yield tail
                if not got_any:
                    raise ProviderError("empty", f"{provider} returned an empty answer")
                self.mode, self.provider = "online", provider
                self.followups = flt.followups
                if notes:
                    self.notice = "; ".join(notes)
                yield from self._finish()
                return
            except ProviderError as err:
                notes.append(err.message)
                if got_any:  # release text the filter was still holding back
                    held = flt.finish()
                    if held:
                        self.text += held
                        yield held
                if self.text:  # part of an answer was already shown; do not restart it
                    warn = f"\n\n⚠️ *The answer was cut off: {err.message}.*"
                    self.text += warn
                    self.mode, self.provider = "online", provider
                    self.notice = "; ".join(notes)
                    yield warn
                    yield from self._finish()
                    return

        # Offline: no provider configured, user chose Offline, or all providers failed.
        if notes:
            self.notice = "Online AI unavailable (" + "; ".join(notes) + ")"
        elif not self.had_any_key and not self.providers:
            self.notice = "No API key configured"
        text, followups = offline_reply(self.prompt, self.profile, self.weak_topics, self.learning_path)
        self.text = text
        self.followups = followups
        self.mode, self.provider = "offline", None
        yield text
        yield from self._finish()

    def _finish(self) -> Iterator[str]:
        self._done = True
        if self.mode == "online":
            label = f"ONLINE · {self.provider}" + (f" ({self.model})" if self.model else "")
            note = f" · {self.notice}" if self.notice else ""
            self.footer = f"\n\n---\n*⚙️ Mode: {label}{note}*"
        else:
            note = f" · {self.notice}" if self.notice else ""
            self.footer = ("\n\n---\n*⚙️ Mode: OFFLINE · built-in NeuroForge tutor engine "
                           f"(rule-based, not an online LLM){note}*")
        yield self.footer

    def full_text(self) -> str:
        """Consume the stream (if needed) and return answer + footer."""
        if not self._done:
            list(self.chunks())
        return self.text + self.footer


def start_reply(user_prompt: str,
                student_profile: Optional[Mapping[str, Any]] = None,
                weak_topics: Optional[List[str]] = None,
                *,
                learning_path: Optional[Mapping[str, Any]] = None,
                history: Optional[List[Mapping[str, Any]]] = None,
                api_provider: str = "Auto",
                keys: Optional[Mapping[str, str]] = None,
                api_key: Optional[str] = None,
                reply_language: str = "Auto",
                model_overrides: Optional[Mapping[str, str]] = None) -> AssistantReply:
    """Create a streaming reply. Pass `keys` (from collect_api_keys) or a single legacy `api_key`."""
    if keys is None:
        keys = collect_api_keys(api_key or "", None, api_provider)
    providers = provider_order(api_provider, keys)
    return AssistantReply(user_prompt, student_profile, weak_topics, learning_path, history,
                          providers, keys, reply_language, model_overrides, had_any_key=bool(keys))


def generate_assistant_reply(*args, **kwargs) -> AssistantReply:
    """Non-streaming convenience: runs the whole reply and returns the finished object."""
    reply = start_reply(*args, **kwargs)
    reply.full_text()
    return reply


def generate_ai_response(user_prompt: str,
                         student_profile: Optional[Dict[str, Any]] = None,
                         weak_topics: Optional[List[str]] = None,
                         api_key: Optional[str] = None,
                         api_provider: str = "Auto",
                         history: Optional[List[Mapping[str, Any]]] = None,
                         learning_path: Optional[Mapping[str, Any]] = None) -> str:
    """Backward-compatible entry point: returns the answer text (with the mode footer)."""
    return generate_assistant_reply(user_prompt, student_profile, weak_topics, api_key=api_key,
                                    api_provider=api_provider, history=history,
                                    learning_path=learning_path).full_text()


# ---------------------------------------------------------------------------
# OFFLINE engine (rule-based Python tutor; honest about its limits)
# ---------------------------------------------------------------------------

_COMPARE = re.compile(r"difference|differences|\bvs\.?\b|\bversus\b|compare|comparison")
_NON_PYTHON = re.compile(
    r"\b(java|javascript|c\+\+|c#|sql|dbms|activation|neural|gradient|pca|regression|"
    r"operating systems?|computer networks?|photosynthesis|quantum|calculus|matrix|probability)\b")
_GREETING = re.compile(r"^\s*(hi|hii|hello|hey|namaste|help|what can you do|who are you)\b[\s!.?]*$")
_NEXT_TOPIC = re.compile(r"what should i (study|learn)|study next|learn next|next topic|what next|recommend")

_R_INDEX = """### 🐞 Diagnosing `IndexError: list index out of range`

This error occurs when you access a list element at an index that doesn't exist.

#### Root Cause
Python lists use **zero-based indexing**. A list of length $N$ has valid indices `0` to `N - 1`.

```python
fruits = ['apple', 'banana', 'cherry']  # len is 3
# Valid indices: 0, 1, 2
# fruits[3] raises IndexError!
```

#### How to Fix It
1. Check the length first with `len(fruits)`.
2. Use negative indexing for the last item: `fruits[-1]`.
3. Prefer `for item in fruits:` over manual index counters."""

_R_KEY = """### 🐞 Diagnosing `KeyError` in Python Dictionaries

A `KeyError` occurs when you look up a key with `dict[key]` that is not in the dictionary.

```python
student = {'name': 'Sam', 'grade': 90}
# student['age']  -> raises KeyError: 'age'
```

#### Fixes
1. **Use `.get(key, default)`** (recommended):
```python
age = student.get('age', 18)  # returns 18 instead of crashing
```
2. **Check with `in`**:
```python
if 'age' in student:
    print(student['age'])
```
3. Use `collections.defaultdict` for automatic defaults."""

_R_TYPE = """### 🐞 Diagnosing `TypeError`

A `TypeError` occurs when an operation or function is applied to an object of the wrong type.

#### Common Scenarios
1. **Concatenating a string with an integer**:
```python
# ❌ 'Score: ' + 95  -> TypeError
# ✅ f'Score: {95}'  or  'Score: ' + str(95)
```
2. **Calling a non-callable object** (`'int' object is not callable`):
```python
sum = 10
# sum([1, 2, 3])  -> TypeError, because the name 'sum' shadows the built-in sum()
```
3. **Missing required positional arguments** in a function call."""

_R_SYNTAX = """### 🐞 Diagnosing `IndentationError` & `SyntaxError`

Python uses indentation to define blocks (function bodies, loops, `if` branches).

#### Rules
- Use **4 spaces per level** and never mix tabs and spaces.
- Every `def`, `if`, `elif`, `else`, `for`, `while` and `class` line ends with a colon (`:`).

```python
def calculate_total(items):
    total = 0              # 4 spaces
    for item in items:     # 4 spaces
        total += item      # 8 spaces
    return total           # 4 spaces
```"""

_R_LIST_TUPLE = """### ⚖️ List vs. Tuple: Core Differences

| Feature | List (`list`) | Tuple (`tuple`) |
| :--- | :--- | :--- |
| **Mutability** | **Mutable** (add, remove, modify) | **Immutable** (frozen once created) |
| **Syntax** | Square brackets: `[1, 2, 3]` | Parentheses: `(1, 2, 3)` |
| **Memory & speed** | Slightly more overhead | More compact, slightly faster to iterate |
| **Dictionary key** | ❌ Not allowed | ✅ Allowed (if contents are hashable) |

```python
shopping = ['apples', 'milk']
shopping.append('bread')       # allowed

gps_point = (37.7749, -122.4194)
# gps_point[0] = 40.0          # raises TypeError
```

**Rule of thumb:** tuples for fixed records and dictionary keys; lists for collections that grow or shrink."""

_R_EQ_IS = """### ⚖️ Equality (`==`) vs. Identity (`is`)

- `==` checks **value equality**: do both objects hold equivalent data?
- `is` checks **identity**: are both names bound to the exact same object (`id(a) == id(b)`)?

```python
a = [1, 2, 3]
b = [1, 2, 3]
c = a

print(a == b)  # True  (same elements)
print(a is b)  # False (different objects)
print(a is c)  # True  (c is an alias of a)
```

💡 **Best practice:** compare against `None` with `is` (`if val is None:`)."""

_R_FOR_WHILE = """### ⚖️ `for` Loop vs. `while` Loop

1. **`for` loop (definite iteration)**: best when you know the collection or the number of iterations; iterates over sequences (`list`, `str`, `dict`, `range()`).
```python
for user in ['Alex', 'Maya', 'Liam']:
    print(user)
```
2. **`while` loop (indefinite iteration)**: best when looping depends on a changing condition; update state carefully to avoid infinite loops.
```python
battery = 100
while battery > 10:
    battery -= 25
```"""

_R_LOOPS = """### 🔁 Python Loops Demystified

Loops repeat a block of code without duplicating it.

#### 1. The `for` loop with `range()`
```python
# range(start, stop, step)
for i in range(1, 6):
    print(f'Step {i}')
```

#### 2. Loop control
- `break`: exit the loop immediately.
- `continue`: skip to the next iteration.
- `else` clause: runs only if the loop finished without hitting `break`.

```python
numbers = [10, 20, 30, 40]
for n in numbers:
    if n == 25:
        print('Found!')
        break
else:
    print('25 is not in the list')  # this prints
```"""

_R_FUNCTIONS = """### ⚙️ Python Functions & Best Practices

Functions group reusable logic into blocks defined with `def`.

```python
def calculate_discount(price: float, discount_pct: float = 10.0) -> float:
    '''Return the price after applying a discount percentage.'''
    savings = price * (discount_pct / 100)
    return price - savings

print(calculate_discount(100.0))        # default: 90.0
print(calculate_discount(100.0, 25.0))  # override: 75.0
```

⚠️ Without an explicit `return <value>`, a function returns `None`.

💡 **Avoid mutable default arguments:** never write `def fn(items=[])`; use `def fn(items=None):` and create the list inside."""

_R_DICT = """### 📚 Python Dictionaries (Hash Maps)

Dictionaries store key-value pairs with average $O(1)$ lookup.

- **Keys must be immutable and hashable** (strings, integers, tuples).
- Values can be anything, including lists and nested dictionaries.

```python
student_record = {'id': 'ST-104', 'name': 'Alex', 'scores': [88, 92, 79]}

status = student_record.get('status', 'Active')   # safe access

for key, val in student_record.items():
    print(f'{key}: {val}')
```"""

_R_VARIABLES = """### 🏷️ Variables & Dynamic Typing in Python

In Python, variables are **labels (references)** pointing to objects in memory, not fixed-type containers.

```python
score = 100        # score references an int
score = 'Perfect'  # now references a str (dynamic typing)

print(type(score))  # <class 'str'>
print(id(score))    # unique object identifier
```

#### Built-in basic types
- `int`: whole numbers of arbitrary size (`42`)
- `float`: decimal numbers (`3.14`)
- `str`: immutable text (`'NeuroForge'`)
- `bool`: `True` or `False`"""

_R_PRACTICE = """### 🎯 Practice Challenge

**Problem: The Element Counter Filter**

Write `filter_long_words(words, min_length)` that returns a dictionary mapping each word with length ≥ `min_length` to its character count.

```python
words = ['ai', 'python', 'neuroforge', 'code', 'ml']
filter_long_words(words, 4)
# Expected: {'python': 6, 'neuroforge': 10, 'code': 4}
```

**Try it yourself first.** Then check the solution:

```python
def filter_long_words(words, min_length):
    return {w: len(w) for w in words if len(w) >= min_length}
```"""

_OFFLINE_CHIPS = ["Explain loops with an example", "Difference between list and tuple",
                  "What should I study next?", "Give me a practice challenge"]

_RULES = [
    ("index", lambda lo: re.search(r"index\s*error|index out of range", lo), _R_INDEX, False),
    ("key", lambda lo: re.search(r"key\s*error", lo), _R_KEY, False),
    ("type", lambda lo: re.search(r"type\s*error", lo), _R_TYPE, False),
    ("syntax", lambda lo: re.search(r"indentation\s*error|syntax\s*error", lo), _R_SYNTAX, False),
    ("list_tuple", lambda lo: _COMPARE.search(lo) and re.search(r"\blists?\b", lo) and re.search(r"\btuples?\b", lo),
     _R_LIST_TUPLE, False),
    ("eq_is", lambda lo: _COMPARE.search(lo) and "==" in lo and re.search(r"\bis\b", lo), _R_EQ_IS, False),
    ("for_while", lambda lo: _COMPARE.search(lo) and re.search(r"\bfor\b", lo) and re.search(r"\bwhile\b", lo)
     and "loop" in lo, _R_FOR_WHILE, False),
    ("loops", lambda lo: re.search(r"\bloops?\b", lo), _R_LOOPS, True),
    ("functions", lambda lo: re.search(r"\bfunctions?\b", lo), _R_FUNCTIONS, True),
    ("dict", lambda lo: re.search(r"\bdict(ionary|ionaries)?\b", lo), _R_DICT, True),
    ("variables", lambda lo: re.search(r"\bvariables?\b|\bdata types?\b|\bdynamic typing\b", lo), _R_VARIABLES, True),
    ("practice", lambda lo: re.search(r"\bpractice\b|\bchallenge\b", lo), _R_PRACTICE, True),
]


def _offline_followups(exclude: str = "") -> List[str]:
    return [c for c in _OFFLINE_CHIPS if exclude.lower() not in c.lower()][:3]


def offline_reply(prompt: str,
                  profile: Optional[Mapping[str, Any]] = None,
                  weak_topics: Optional[List[str]] = None,
                  learning_path: Optional[Mapping[str, Any]] = None) -> Tuple[str, List[str]]:
    """Rule-based answer. Returns (markdown, follow-up suggestions). Never claims to be an LLM."""
    profile = profile or {}
    weak_topics = weak_topics or [g.get("topic") for g in (learning_path or {}).get("knowledge_gaps", [])]
    weak_topics = [t for t in weak_topics if t]
    lower = prompt.lower()
    first = str(profile.get("name") or "Student").split()[0]
    level = profile.get("knowledge_level", "Beginner")

    note = ""
    if weak_topics:
        note = (f"> 💡 **Personalized note for {first}:** you're currently reinforcing "
                f"**{', '.join(weak_topics[:2])}**, so keep those in mind while reading this.\n\n")

    # Personalized "what next" works offline because it only needs the learning path.
    if _NEXT_TOPIC.search(lower) and learning_path and learning_path.get("recommended_topic"):
        topic = learning_path["recommended_topic"]
        reason = learning_path.get("recommendation_reason", "")
        return (f"### 🧭 Your suggested next step\n\n**{topic}**\n\n{reason}\n\n"
                "Open **🗺️ My Learning Path** to start, or **🎯 Practice & Quiz** for adaptive drills."), \
            _offline_followups("study next")

    if _GREETING.match(lower):
        return (f"Hello {first}! I'm the NeuroForge tutor, currently in **OFFLINE mode** "
                f"(you're at the **{level}** level).\n\n"
                "Offline I can explain core Python concepts (loops, functions, dictionaries, variables), "
                "diagnose common errors (`IndexError`, `KeyError`, `TypeError`, `SyntaxError`), compare "
                "`list` vs `tuple` and `==` vs `is`, give a practice challenge, and suggest your next "
                "topic from your learning path.\n\n"
                "For open-ended questions in any subject, quizzes, Hinglish and follow-ups, connect a "
                "Gemini or OpenAI key (sidebar → AI Assistant Engine Config)."), _offline_followups()

    for name, predicate, response, generic in _RULES:
        if predicate(lower) and not (generic and _NON_PYTHON.search(lower)):
            return note + response, _offline_followups(name.replace("_", " "))

    short = prompt.strip().replace("\n", " ")
    short = short[:80] + ("…" if len(short) > 80 else "")
    return (
        "### ℹ️ This question needs the online AI assistant\n\n"
        f"I'm in **OFFLINE mode**, so I can't answer *\"{short}\"*. The offline engine is a "
        "rule-based tutor for a fixed set of Python topics. It is not an LLM and can't handle "
        "open-ended questions, other subjects, quizzes/MCQs, Hinglish translation or follow-ups on "
        "earlier answers.\n\n"
        "**To unlock these:** add a Gemini or OpenAI API key in the sidebar (AI Assistant Engine "
        "Config) or in Streamlit secrets.\n\n"
        "**Meanwhile:** use **🎯 Practice & Quiz** for adaptive questions and **🗺️ My Learning Path** "
        "for your next topic."), _offline_followups()
