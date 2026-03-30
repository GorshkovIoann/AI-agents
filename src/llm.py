import json
from urllib import request, error


class LLM:
    def __init__(self, api_key: str, base_url: str, model: str):
        self.enabled = bool(api_key and model)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def ask_json(self, system: str, user: str) -> dict:
        if not self.enabled:
            raise RuntimeError("LLM is disabled")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode("utf-8")
        except error.HTTPError as e:
            raise RuntimeError(f"OpenRouter request failed: {e.code} {e.reason}") from e
        except Exception as e:
            raise RuntimeError(f"OpenRouter request failed: {e}") from e

        parsed = json.loads(body)
        text = parsed["choices"][0]["message"]["content"].strip()

        try:
            return json.loads(text)
        except Exception:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(text[start : end + 1])
            raise ValueError(f"LLM returned invalid JSON:\n{text}")
