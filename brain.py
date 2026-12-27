"""The brain: one function, three interchangeable backends.

claude     Claude API (needs ANTHROPIC_API_KEY, paid)
gemini     Gemini API (needs GEMINI_API_KEY; has a free tier with limits)
ollama     local model through Ollama (free)
heuristic  rule-based stand-in, no model at all (free, prep agent only)
"""
import json
import os
import time

SMART = "claude-opus-5-5"
WORKER = "claude-sonnet-5-5"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
# Model names change often. This is a small model offered on the free tier; the dashboard
# lets you type another one if Google has renamed it.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


GEMINI_INSTALL_HINT = ("The Gemini package is not installed in this Python environment. "
                       "Run: pip install google-genai   then restart the app.")


def gemini_package_status():
    """Return (installed, message) so the app can explain what is missing."""
    try:
        from google import genai  # noqa: F401
    except ImportError:
        return False, GEMINI_INSTALL_HINT
    return True, "Gemini package installed."


class ClaudeBrain:
    label = "Claude"

    def __init__(self, client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic(max_retries=4)
        self.client = client
        self.tokens = {"input": 0, "output": 0}

    def think(self, system, user, schema, model=WORKER):
        r = self.client.messages.parse(
            model=model, max_tokens=16000, system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema)
        self.tokens["input"] += r.usage.input_tokens
        self.tokens["output"] += r.usage.output_tokens
        if r.parsed_output is None:
            raise RuntimeError(f"No usable answer from Claude (stop reason: {r.stop_reason})")
        return r.parsed_output


def _context_size(text):
    """Ollama silently cuts off prompts that do not fit, so size the window to the prompt.
    Rough rule: 3 characters per token, plus room for the answer."""
    need = len(text) // 3 + 2500
    size = 4096
    while size < need and size < 32768:
        size *= 2
    return size


class GeminiBrain:
    label = "Gemini"

    """Keys are never written to disk. Pass api_key, or set GEMINI_API_KEY / GOOGLE_API_KEY."""

    def __init__(self, model=DEFAULT_GEMINI_MODEL, api_key=None, client=None):
        if client is None:
            try:
                from google import genai
            except ImportError as e:
                raise ImportError(GEMINI_INSTALL_HINT) from e
            client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.client, self.model = client, model
        self.tokens = {"input": 0, "output": 0}

    def think(self, system, user, schema, model=None):
        from google.genai import types
        r = self.client.models.generate_content(
            model=self.model, contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system, response_mime_type="application/json",
                response_schema=schema))
        u = r.usage_metadata
        if u:
            self.tokens["input"] += u.prompt_token_count or 0
            self.tokens["output"] += u.candidates_token_count or 0
        if not r.text:  # blocked or empty; a ValueError makes the agent ask again
            raise ValueError("Gemini returned no text")
        return schema.model_validate_json(r.text)


class OllamaBrain:
    label = "Ollama model"

    def __init__(self, model=DEFAULT_OLLAMA_MODEL, timeout=900):
        self.model, self.timeout = model, timeout
        self.on_progress = None  # optional function(pieces_so_far, seconds_elapsed)

    def think(self, system, user, schema, model=None):
        import ollama
        started = time.time()
        stream = ollama.Client(timeout=self.timeout).chat(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            format=schema.model_json_schema(),
            options={"num_ctx": _context_size(system + user), "temperature": 0},
            stream=True)
        parts = []
        for chunk in stream:
            parts.append(chunk.message.content or "")
            if self.on_progress:
                self.on_progress(len(parts), time.time() - started)
        return schema.model_validate_json("".join(parts))


class HeuristicBrain:
    label = "built-in rules"

    """Follows the same rules as the prompt, with no model. Useful for testing the
    pipeline for free and as a baseline to compare other brains against."""

    def think(self, system, user, schema, model=None):
        if schema.__name__ == "Review":
            from . import policy
            return schema(**policy.decide(json.loads(user)))
        if schema.__name__ != "PrepPlan":
            raise NotImplementedError("HeuristicBrain only knows how to prepare and supervise")
        ctx = json.loads(user)
        scan = ctx["leakage_scan"]
        drop = [f["column"] for f in scan if f["action"] == "drop"]
        dates = [c for c, i in ctx["profile"]["columns"].items()
                 if i.get("looks_like_date") or i.get("kind") == "datetime"]
        return schema(
            drop_columns=drop, date_columns=dates, numeric_impute="median",
            features=[], keep_despite_leak_warning=[],
            rationale="Rule-based plan: dropped identifier, constant and leaking columns, "
                      "expanded date columns, median imputation, no engineered features.")


def ollama_status(model=DEFAULT_OLLAMA_MODEL):
    """Return (ready, message) so the app can explain what is missing."""
    try:
        import ollama
    except ImportError:
        return False, "The ollama Python package is missing. Run: pip install ollama"
    try:
        listing = ollama.Client(timeout=5).list()
    except Exception:  # noqa: BLE001 - any connection problem means the same thing to the user
        return False, "Cannot reach Ollama. Open the Ollama app (or run `ollama serve`), then try again."
    items = listing["models"] if isinstance(listing, dict) else listing.models
    names = [m.get("model") if isinstance(m, dict) else m.model for m in items]
    if model in names or f"{model}:latest" in names:
        return True, f"Ollama is running and '{model}' is ready."
    return False, (f"Ollama is running but '{model}' is not downloaded. "
                   f"Run: ollama pull {model}   (installed: {', '.join(names) or 'none'})")


def get_brain(name=None, model=None):
    name = name or os.environ.get("DSTEAM_BRAIN", "claude")
    if name == "ollama":
        return OllamaBrain(model or DEFAULT_OLLAMA_MODEL)
    if name == "gemini":
        return GeminiBrain(model or DEFAULT_GEMINI_MODEL)
    return {"claude": ClaudeBrain, "heuristic": HeuristicBrain}[name]()
