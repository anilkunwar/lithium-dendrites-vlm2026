"""Ollama chat client for Qwen: thinking switch, native tool calls, images, and a log of every exchange.

Qwen3 / Qwen3-VL features used here:
- `think`: thinking builds return their reasoning in message.thinking; it is saved, never trusted as evidence.
- tools: the model calls probes itself; a final `submit_*` tool carries the structured answer (thinking builds
  follow tool schemas more reliably than a `format` schema).
- images: several frames in one message, each named in the text with its frame index and time (Ollama has no
  video input, so the time order is given in words).

Robustness:
- Sampling follows Qwen's recommendations instead of greedy decoding, which can loop until num_predict (one
  observer description ran to 28k characters): instruct temperature 0.7, top_p 0.8, top_k 20, presence_penalty
  1.5; thinking temperature 0.6, top_p 0.95, top_k 20. Set per role with the scripts' --temperature options.
- Text fields carry maxLength in the schemas; answers are clipped to the schema (long strings cut, numbers
  clipped to their range, integers rounded, long lists cut) before validation, and every clip is logged.
- A truncated (done_reason "length") or invalid answer is retried once with the error in the prompt.
- HTTP 5xx and timeouts are retried with a pause; a missing model gives a clear error (check_models); other
  HTTP errors raise OllamaError with Ollama's own message.
- Tool loops keep the context bounded: tool results enter the history cut to TOOL_CHARS (the full result stays in
  the probe log under its id), validation errors to ERROR_CHARS; above COMPRESS of num_ctx older tool results are
  shortened to one line, above SUBMIT_ONLY only the submit tool is offered; if Ollama still reports a context
  overflow, the history is compressed further and the turn retried once.
- unload_others: before using a model, other loaded models are unloaded, so two large models do not compete for
  GPU memory.
"""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request

from pydantic import BaseModel, ValidationError

TOOL_CHARS, ERROR_CHARS, SHORT_CHARS = 1500, 800, 160
COMPRESS, SUBMIT_ONLY = 0.70, 0.85  # fractions of num_ctx used by the last prompt

SAMPLING = {"instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
            "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}}


class OllamaError(RuntimeError):
    """A request Ollama rejected (not retried); the message is Ollama's."""


class ContextFull(OllamaError):
    pass


def inline_refs(schema):
    """Pydantic JSON schema with $defs inlined (tool parameter schemas should not use $ref)."""
    defs = schema.pop("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(dict(defs[x["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in x.items() if k != "title"}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(schema)


def submit_tool(name, model: type[BaseModel], description):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": inline_refs(model.model_json_schema())}}


def b64(images):
    return [base64.b64encode(i).decode() for i in images]


def parse_json(text):
    """JSON object from a reply that may wrap it in a code fence or text (None if there is none)."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text or "", re.S) or re.search(r"(\{.*\})", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def cut(x, n):
    x = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return x if len(x) <= n else x[:n] + " ..."


def estimate_tokens(messages, image_tokens=400):
    """Rough upper estimate of the prompt size: ~3 characters per token, plus each image."""
    chars = sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls", []))) for m in messages)
    return chars / 3 + image_tokens * sum(len(m.get("images", [])) for m in messages)


def tool_text(result, n):
    """Tool result for the history, at most n characters; the id points to the full result in the probe log."""
    text = json.dumps(result, ensure_ascii=False)
    if len(text) <= n:
        return text
    rid = result.get("id") if isinstance(result, dict) else None
    return text[:n] + f" ...(cut; full result: {rid or 'in the log'})"


def clip_to_schema(data, schema, path="", log=None):
    """Bring data inside an inlined JSON schema: cut strings to maxLength and lists to maxItems, round integers,
    clip numbers to minimum / maximum. Changes are appended to log as text."""
    log = [] if log is None else log
    if "anyOf" in schema:
        if data is None:
            return data
        branch = next((s for s in schema["anyOf"] if s.get("type") != "null"), {})
        return clip_to_schema(data, branch, path, log)
    t = schema.get("type")
    if t == "object" and isinstance(data, dict):
        props = schema.get("properties", {})
        return {k: clip_to_schema(v, props[k], f"{path}.{k}", log) if k in props else v for k, v in data.items()}
    if t == "array" and isinstance(data, list):
        n = schema.get("maxItems")
        if n is not None and len(data) > n:
            log.append(f"{path}: {len(data)} items cut to {n}")
            data = data[:n]
        return [clip_to_schema(v, schema.get("items", {}), f"{path}[{i}]", log) for i, v in enumerate(data)]
    if t == "string" and isinstance(data, str):
        n = schema.get("maxLength")
        if n is not None and len(data) > n:
            log.append(f"{path}: {len(data)} characters cut to {n}")
            return data[:n]
        return data
    if t in ("integer", "number") and isinstance(data, (int, float)) and not isinstance(data, bool):
        v = data
        if t == "integer" and v != int(v):
            v = int(round(v))
        lo, hi = schema.get("minimum"), schema.get("maximum")
        if lo is not None and v < lo:
            v = lo
        if hi is not None and v > hi:
            v = hi
        if v != data:
            log.append(f"{path}: {data} -> {v}")
        return v
    return data


class Qwen:
    def __init__(self, host="http://127.0.0.1:11434", timeout=900, num_ctx=65536, log_path=None, sampling=None,
                 retries=2, keep_alive="10m", unload_others=True):
        self.host, self.timeout, self.num_ctx, self.log_path = host.rstrip("/"), timeout, num_ctx, log_path
        self.sampling = {k: dict(v) for k, v in SAMPLING.items()}
        for k, v in (sampling or {}).items():
            self.sampling[k].update({kk: vv for kk, vv in v.items() if vv is not None})
        self.retries, self.keep_alive, self.unload_others = retries, keep_alive, unload_others
        self.current = None
        self.last_failure = None  # why the last session gave no answer

    # ------------------------------------------------------------ server
    def request(self, path, body=None, timeout=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"{self.host}{path}", data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return json.loads(r.read())

    def installed(self):
        names = set()
        for m in self.request("/api/tags", timeout=30).get("models", []):
            n = m.get("name") or m.get("model", "")
            names |= {n, n[:-7] if n.endswith(":latest") else n + ":latest"}
        return names

    def check_models(self, models):
        """Stop with a clear message if a model is not installed on the server."""
        try:
            have = self.installed()
        except (urllib.error.URLError, OSError) as e:
            raise SystemExit(f"cannot reach Ollama at {self.host} ({e}); start it with `ollama serve`")
        missing = sorted({m for m in models if m} - have)
        if missing:
            raise SystemExit(f"model(s) not installed on {self.host}: {', '.join(missing)}. Install with "
                             f"`ollama pull <name>` or choose installed ones (`ollama list`).")

    def use(self, model):
        """Unload the other loaded models before switching (frees GPU memory for this one)."""
        if not self.unload_others or model == self.current:
            return
        try:
            loaded = [m.get("name") or m.get("model") for m in self.request("/api/ps", timeout=30).get("models", [])]
            for m in loaded:
                if m and m != model and m != f"{model}:latest":
                    self.request("/api/generate", {"model": m, "keep_alive": 0}, timeout=120)
        except (urllib.error.URLError, OSError):
            pass  # unloading is an optimization only
        self.current = model

    # ------------------------------------------------------------ chat
    def chat(self, model, messages, think=None, tools=None, fmt=None, num_predict=8192, seed=None, tag="", **opts):
        self.use(model)
        sampling = dict(self.sampling["thinking" if think else "instruct"])
        sampling.update({k: v for k, v in opts.items() if v is not None})
        body = {"model": model, "messages": messages, "stream": False, "keep_alive": self.keep_alive,
                "options": {**sampling, "num_ctx": self.num_ctx, "num_predict": num_predict}}
        if seed is not None:
            body["options"]["seed"] = seed
        if think is not None:
            body["think"] = think
        if tools:
            body["tools"] = tools
        if fmt is not None:
            body["format"] = fmt
        t0 = time.time()
        for attempt in range(self.retries + 1):
            if attempt and seed is not None:
                body["options"]["seed"] = seed + 1000 * attempt  # the same seed would repeat the same failing output
            try:
                raw = self.request("/api/chat", body)
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code == 404:
                    raise SystemExit(f"Ollama 404 for model {model!r}: {detail}. Install it with `ollama pull {model}` "
                                     "or pass an installed model name.")
                self.record({"tag": tag, "model": model, "error": f"HTTP {e.code}: {detail}", "attempt": attempt})
                if "exceed" in detail and "context" in detail:
                    raise ContextFull(f"{model}: {detail}")
                if e.code < 500 or attempt == self.retries:
                    raise OllamaError(f"HTTP {e.code} from {model} ({tag}): {detail}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                self.record({"tag": tag, "model": model, "error": str(e), "attempt": attempt})
                if attempt == self.retries:
                    raise
            time.sleep(10 * (attempt + 1))
        msg = raw.get("message", {})
        msg["done_reason"] = raw.get("done_reason")
        msg["prompt_eval_count"] = raw.get("prompt_eval_count")
        self.record({"tag": tag, "model": model, "think": think, "seconds": round(time.time() - t0, 1),
                     "options": body["options"],
                     "last_request": [{**m, "images": len(m["images"])} if m.get("images") else m
                                      for m in messages[-2:]],
                     "thinking": msg.get("thinking", ""), "content": msg.get("content", ""),
                     "tool_calls": msg.get("tool_calls", []), "done_reason": raw.get("done_reason"),
                     "eval_count": raw.get("eval_count"), "prompt_eval_count": raw.get("prompt_eval_count")})
        return msg

    def record(self, rec):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def ask(self, model, prompt, images, schema: type[BaseModel], think=None, tag="", parse=None, tries=2, **kw):
        """One structured request (format = schema). parse(data) -> (answer or None, error) replaces plain schema
        validation (after clipping). A truncated or invalid answer is retried with the error in the prompt.
        Returns (answer or None, last message)."""
        fmt = schema.model_json_schema()
        inlined = inline_refs(schema.model_json_schema())
        note, msg = "", {}
        for k in range(tries):
            msgs = [{"role": "user", "content": prompt + note, **({"images": b64(images)} if images else {})}]
            msg = self.chat(model, msgs, think=think, fmt=fmt, tag=f"{tag}" if k == 0 else f"{tag}_retry{k}", **kw)
            content = msg.get("content", "")
            if msg.get("done_reason") == "length":
                error = f"the answer was cut off after {len(content)} characters (output limit)"
            else:
                data = parse_json(content)
                if data is None:
                    error = "the answer is not valid JSON"
                else:
                    clips = []
                    data = clip_to_schema(data, inlined, log=clips)
                    if parse:
                        answer, error = parse(data)
                    else:
                        try:
                            answer, error = schema.model_validate(data), None
                        except ValidationError as e:
                            answer, error = None, str(e)[:1500]
                    self.record({"tag": tag, "clipped": clips, "parse_error": error})
                    if answer is not None:
                        return answer, msg
            self.record({"tag": tag, "invalid": error, "attempt": k})
            note = (f"\n\nYour previous answer was rejected: {error}. Answer again with valid JSON. Keep every text "
                    "field to one or two short sentences.")
        return None, msg

    def session(self, model, messages, tools, dispatch, submit_name, schema: type[BaseModel], think=True,
                max_turns=30, max_calls=40, check=None, tag="", **kw):
        """Tool loop: the model calls probes (dispatch(name, args) -> dict) until it calls submit_name.

        check(answer) -> list of problems; if not empty, they are sent back once per turn for a correction.
        Returns (answer or None, thinking texts)."""
        thoughts, calls, submit_only, told, nudged, bad, last_problem = [], 0, False, False, False, 0, ""
        self.last_failure = None
        inlined = inline_refs(schema.model_json_schema())
        for turn in range(max_turns):
            left = max_turns - turn
            if left <= 3:
                submit_only = True  # last turns: only the answer
            if turn >= 2 * max_turns // 3 and not nudged:
                messages.append({"role": "user", "content": f"{left} turns left. Finish now: call {submit_name}"
                                 + (f" and fix: {cut(last_problem, ERROR_CHARS)}" if last_problem else "") + "."})
                nudged = True
            offered = tools if (calls < max_calls and not submit_only) else \
                [t for t in tools if t["function"]["name"] == submit_name]
            turn_kw = dict(kw)
            if bad:  # a new seed after a malformed tool call, so the model does not repeat it
                turn_kw["seed"] = (kw.get("seed") or 0) + 100 * bad
            try:
                msg = self.chat(model, messages, think=think, tools=offered, tag=f"{tag}#{turn}", **turn_kw)
            except ContextFull:
                # compress everything but the last two tool results, offer only the submit tool, retry once
                self.compress(messages, keep=2, chars=SHORT_CHARS // 2)
                submit_only = True
                messages.append({"role": "user", "content": f"The context is full. Call {submit_name} now with "
                                 "what you have measured."})
                offered = [t for t in tools if t["function"]["name"] == submit_name]
                msg = self.chat(model, messages, think=think, tools=offered, tag=f"{tag}#{turn}_retry", **turn_kw)
            except OllamaError as e:
                # Ollama answers 500 when it cannot parse the model's tool call (e.g. "invalid character ':' after
                # array element"); ask again with a new seed instead of ending the session
                if "HTTP 5" not in str(e) or bad >= 3:
                    raise
                bad += 1
                messages.append({"role": "user", "content": "Your last tool call could not be parsed (invalid JSON in "
                                 "its arguments). Call the tool again with valid JSON arguments."})
                self.record({"tag": tag, "malformed_tool_call": str(e)[:300], "count": bad})
                continue
            # prompt_eval_count leaves out a prefix reused from Ollama's cache, so also estimate from the text
            used = max(msg.get("prompt_eval_count") or 0, estimate_tokens(messages)) / self.num_ctx
            if used > COMPRESS:
                n = self.compress(messages, keep=4, chars=SHORT_CHARS)
                if n:
                    self.record({"tag": tag, "context": f"{used:.0%} of num_ctx; {n} tool results shortened"})
            if used > SUBMIT_ONLY:
                submit_only = True
            if msg.get("thinking"):
                thoughts.append(msg["thinking"])
            tcs = msg.get("tool_calls") or []
            messages.append({"role": "assistant", "content": msg.get("content", ""),
                             **({"tool_calls": tcs} if tcs else {})})
            if submit_only and not told:
                messages.append({"role": "user", "content": f"The context is nearly full: no more probes. Call "
                                 f"{submit_name} with what you have measured."})
                told = True
            if not tcs:
                if msg.get("done_reason") == "length":
                    messages.append({"role": "user", "content": "Your answer was cut off (output limit). Be brief: "
                                     f"call a probe, or call {submit_name} with short text fields."})
                    continue
                data = parse_json(msg.get("content", "") or "")
                if data is not None:
                    answer, problem = self._validate(schema, inlined, data, check, tag)
                    if answer is not None:
                        return answer, thoughts
                    last_problem = problem
                    messages.append({"role": "user", "content": f"Not accepted: {cut(problem, ERROR_CHARS)}. "
                                     f"Call {submit_name}."})
                else:
                    messages.append({"role": "user", "content": f"Call a probe, or call {submit_name} with your answer."})
                continue
            for tc in tcs:
                fn = tc.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                if name == submit_name:
                    answer, problem = self._validate(schema, inlined, args, check, tag)
                    if answer is not None:
                        return answer, thoughts
                    last_problem = problem
                    result = {"accepted": False, "problems": cut(problem, ERROR_CHARS)}
                elif calls >= max_calls or submit_only:
                    result = {"error": f"no more probes; call {submit_name} now"}
                else:
                    calls += 1
                    try:
                        result = dispatch(name, args)
                    except Exception as e:  # report any probe failure to the model instead of stopping
                        result = {"error": f"{type(e).__name__}: {e}"}
                    if calls == max_calls:
                        result = {**result, "budget": f"last probe; call {submit_name} next"}
                messages.append({"role": "tool", "tool_name": name, "content": tool_text(result, TOOL_CHARS)})
        self.last_failure = (f"no accepted {submit_name} after {max_turns} turns ({calls} probe calls)"
                             + (f"; last problem: {cut(last_problem, 300)}" if last_problem else "; it never submitted"))
        self.record({"tag": tag, "failure": self.last_failure})
        return None, thoughts

    @staticmethod
    def compress(messages, keep, chars):
        """Shorten all but the last `keep` tool messages to `chars` characters; returns how many changed."""
        idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        n = 0
        for i in idx[:max(0, len(idx) - keep)]:
            c = messages[i]["content"]
            if len(c) > chars:
                messages[i] = {**messages[i], "content": c[:chars] + " ...(shortened)"}
                n += 1
        return n

    def _validate(self, schema, inlined, data, check, tag):
        clips = []
        data = clip_to_schema(data, inlined, log=clips)
        try:
            answer = schema.model_validate(data)
        except ValidationError as e:
            self.record({"tag": tag, "clipped": clips, "parse_error": str(e)[:1500]})
            return None, str(e)[:2000]
        problems = check(answer) if check else []
        self.record({"tag": tag, "clipped": clips, "parse_error": problems or None})
        return (answer, None) if not problems else (None, problems)


def add_args(p, instruct=True, thinking=True):
    """Common Ollama options of the scripts."""
    if instruct:
        p.add_argument("--temperature", type=float, help=f"instruct sampling temperature (default {SAMPLING['instruct']['temperature']})")
    if thinking:
        p.add_argument("--reason-temperature", type=float,
                       help=f"thinking sampling temperature (default {SAMPLING['thinking']['temperature']})")
    p.add_argument("--retries", type=int, default=2, help="retries after an HTTP 5xx or timeout")
    p.add_argument("--keep-alive", default="10m", help="how long Ollama keeps a model loaded")
    p.add_argument("--no-unload", action="store_true", help="do not unload other models before switching")


def from_args(a, log_path):
    return Qwen(a.host, a.timeout, a.num_ctx, log_path,
                sampling={"instruct": {"temperature": getattr(a, "temperature", None)},
                          "thinking": {"temperature": getattr(a, "reason_temperature", None)}},
                retries=a.retries, keep_alive=a.keep_alive, unload_others=not a.no_unload)
