"""Ollama chat client for Qwen: thinking switch, native tool calls, images, and a log of every exchange.

Qwen3 / Qwen3-VL features used here:
- `think`: thinking builds return their reasoning in message.thinking; it is saved, never trusted as evidence.
- tools: the model calls probes itself; a final `submit_*` tool carries the structured answer (thinking builds
  follow tool schemas more reliably than a `format` schema).
- images: several frames in one message, each named in the text with its frame index and time (Ollama has no
  video input, so the time order is given in words).
"""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.request

from pydantic import BaseModel, ValidationError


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
    """JSON object from a reply that may wrap it in a code fence or text."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    return json.loads(m.group(1)) if m else None


class Qwen:
    def __init__(self, host="http://127.0.0.1:11434", timeout=900, num_ctx=32768, log_path=None):
        self.host, self.timeout, self.num_ctx, self.log_path = host.rstrip("/"), timeout, num_ctx, log_path

    def chat(self, model, messages, think=None, tools=None, fmt=None, temperature=0.0, num_predict=8192,
             seed=None, tag=""):
        body = {"model": model, "messages": messages, "stream": False,
                "options": {"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": num_predict}}
        if seed is not None:
            body["options"]["seed"] = seed
        if think is not None:
            body["think"] = think
        if tools:
            body["tools"] = tools
        if fmt is not None:
            body["format"] = fmt
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            raw = json.loads(r.read())
        msg = raw.get("message", {})
        self.record({"tag": tag, "model": model, "think": think, "seconds": round(time.time() - t0, 1),
                     "last_request": [{**m, "images": len(m["images"])} if m.get("images") else m
                                      for m in messages[-2:]],
                     "thinking": msg.get("thinking", ""), "content": msg.get("content", ""),
                     "tool_calls": msg.get("tool_calls", []),
                     "eval_count": raw.get("eval_count"), "prompt_eval_count": raw.get("prompt_eval_count")})
        return msg

    def record(self, rec):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def ask(self, model, prompt, images, schema: type[BaseModel], think=None, tag="", **kw):
        """One structured request (format = schema); returns (answer or None, message)."""
        msgs = [{"role": "user", "content": prompt, **({"images": b64(images)} if images else {})}]
        msg = self.chat(model, msgs, think=think, fmt=schema.model_json_schema(), tag=tag, **kw)
        try:
            return schema.model_validate_json(msg.get("content", "")), msg
        except ValidationError:
            data = parse_json(msg.get("content", ""))
            try:
                return (schema.model_validate(data) if data else None), msg
            except ValidationError:
                return None, msg

    def session(self, model, messages, tools, dispatch, submit_name, schema: type[BaseModel], think=True,
                max_turns=30, max_calls=40, check=None, tag="", **kw):
        """Tool loop: the model calls probes (dispatch(name, args) -> dict) until it calls submit_name.

        check(answer) -> list of problems; if not empty, they are sent back once per turn for a correction.
        Returns (answer or None, thinking texts)."""
        thoughts, calls = [], 0
        for turn in range(max_turns):
            offered = tools if calls < max_calls else [t for t in tools if t["function"]["name"] == submit_name]
            msg = self.chat(model, messages, think=think, tools=offered, tag=f"{tag}#{turn}", **kw)
            if msg.get("thinking"):
                thoughts.append(msg["thinking"])
            tcs = msg.get("tool_calls") or []
            messages.append({"role": "assistant", "content": msg.get("content", ""),
                             **({"tool_calls": tcs} if tcs else {})})
            if not tcs:
                data = parse_json(msg.get("content", "") or "")
                if data is not None:
                    tcs_answer = self._validate(schema, data, check)
                    if tcs_answer[0] is not None:
                        return tcs_answer[0], thoughts
                    messages.append({"role": "user", "content": f"Not accepted: {tcs_answer[1]}. Call {submit_name}."})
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
                    answer, problem = self._validate(schema, args, check)
                    if answer is not None:
                        return answer, thoughts
                    result = {"accepted": False, "problems": problem}
                elif calls >= max_calls:
                    result = {"error": f"probe budget ({max_calls}) used; call {submit_name} now"}
                else:
                    calls += 1
                    try:
                        result = dispatch(name, args)
                    except Exception as e:  # report any probe failure to the model instead of stopping
                        result = {"error": f"{type(e).__name__}: {e}"}
                    if calls == max_calls:
                        result = {**result, "budget": f"last probe; call {submit_name} next"}
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})
        return None, thoughts

    @staticmethod
    def _validate(schema, data, check):
        try:
            answer = schema.model_validate(data)
        except ValidationError as e:
            return None, str(e)[:2000]
        problems = check(answer) if check else []
        return (answer, None) if not problems else (None, problems)
