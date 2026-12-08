"""AI 모델 호출을 한곳에 모은 파일 (12/8, 클라우드 배포)

LLM_PROVIDER 로 어디에 물을지 골라요.
- ollama (기본): 지금까지처럼 OLLAMA_URL 의 Ollama. 팀 개발 환경은 아무것도 바꿀 필요 없어요
- bedrock: AWS Bedrock (서버용). GPU 가 없는 서버라 Ollama 대신 써요
    BEDROCK_MODEL  (기본 qwen.qwen3-vl-235b-a22b: 글과 사진을 한 모델로, 지금 쓰는 qwen 과 같은 계열)
    AWS_REGION     (기본 ap-southeast-2)
    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY  (Bedrock 호출 권한만 있는 키, k8s Secret)

부르는 쪽은 generate / chat_json / vision 세 가지만 알면 돼요. 실패하면 LLMError 를 던져요.
"""
import base64
import json
import os
import re

import httpx

from ..config import OLLAMA_NUM_CTX, OLLAMA_URL

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
TEXT_MODEL = "qwen2.5:7b-instruct-q4_K_M"                       # Ollama 글 모델
VISION_MODEL = os.getenv("VISION_MODEL") or "qwen2.5vl:7b"     # Ollama 사진 모델 (.env 에 빈칸이어도 기본값)
BEDROCK_MODEL = os.getenv("BEDROCK_MODEL") or "qwen.qwen3-vl-235b-a22b"
AWS_REGION = os.getenv("AWS_REGION") or "ap-southeast-2"


class LLMError(httpx.HTTPError):
    """AI 서버가 답하지 않았거나 빈 답을 줬어요.
    httpx.HTTPError 의 한 종류라서, 원래 Ollama 오류를 잡던 except httpx.HTTPError 가 그대로 잡아 503 을 보여 줘요"""


def model_name(vision: bool = False) -> str:
    if PROVIDER == "bedrock":
        return BEDROCK_MODEL
    return VISION_MODEL if vision else TEXT_MODEL


# ---------- Bedrock ----------
_client = None


def _bedrock():
    global _client
    if _client is None:
        import boto3  # Ollama 만 쓰는 개발 환경에서는 불러오지 않아요
        from botocore.config import Config
        _client = boto3.client("bedrock-runtime", region_name=AWS_REGION,
                               config=Config(read_timeout=120, retries={"max_attempts": 2, "mode": "standard"}))
    return _client


def _converse(content: list, system: str | None, max_tokens: int) -> str:
    from botocore.exceptions import BotoCoreError, ClientError
    req = {
        "modelId": BEDROCK_MODEL,
        "messages": [{"role": "user", "content": content}],
        "inferenceConfig": {"temperature": 0, "maxTokens": max_tokens},
    }
    if system:
        req["system"] = [{"text": system}]
    try:
        res = _bedrock().converse(**req)
    except (BotoCoreError, ClientError) as exc:
        raise LLMError(str(exc)) from exc
    parts = res.get("output", {}).get("message", {}).get("content", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise LLMError("빈 AI 응답")
    return text


def _json_text(text: str) -> str:
    """Bedrock 은 Ollama 의 format=json 같은 강제가 없어서, 답에서 JSON 객체 부분만 꺼내요 (```json 울타리 등 제거)"""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise LLMError("AI 응답에 JSON 이 없어요")
    return m.group(0)


JSON_RULE = "\n\n반드시 JSON 객체 하나만 답해. 설명, 마크다운, 코드 울타리(```)는 쓰지 마."


# ---------- 공개 함수 ----------
def generate(prompt: str, timeout: float = 120, json_mode: bool = False, max_tokens: int = 2048) -> str:
    """프롬프트 하나 → 글 답. json_mode 면 JSON 글자만 돌려줘요"""
    if PROVIDER == "bedrock":
        text = _converse([{"text": prompt + (JSON_RULE if json_mode else "")}], None, max_tokens)
        return _json_text(text) if json_mode else text
    payload = {
        "model": TEXT_MODEL, "prompt": prompt, "stream": False,
        # num_ctx가 없으면 2048토큰에서 잘려 [반드시 지킬 규칙]과 복용방법이 버려졌어요 (11/11 레녹스정 용량을 지어냄)
        "options": {"temperature": 0, "num_ctx": OLLAMA_NUM_CTX},
    }
    if json_mode:
        payload["format"] = "json"
    try:
        res = httpx.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=timeout)
        res.raise_for_status()
        answer = res.json().get("response", "")
    except (httpx.HTTPError, ValueError) as exc:
        raise LLMError(str(exc)) from exc
    if not isinstance(answer, str) or not answer.strip():
        raise LLMError("빈 AI 응답")
    return answer.strip()


def chat_json(system: str, user: str, schema: dict, timeout: float = 60) -> dict:
    """시스템 지시 + 손님 말 → schema 모양의 dict"""
    if PROVIDER == "bedrock":
        rule = "\n\n답은 이 JSON Schema 를 따르는 JSON 객체 하나로만 해:\n" + json.dumps(schema, ensure_ascii=False) + JSON_RULE
        return json.loads(_json_text(_converse([{"text": user}], system + rule, 512)))
    try:
        res = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=timeout, json={
            "model": TEXT_MODEL, "stream": False, "format": schema,
            "options": {"temperature": 0, "num_ctx": OLLAMA_NUM_CTX},   # AI 질문과 같은 값 (모델 다시 올리기 방지)
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        })
        res.raise_for_status()
        return json.loads(res.json()["message"]["content"])
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise LLMError(str(exc)) from exc


def vision(prompt: str, image_b64: str, max_tokens: int = 300, timeout: float = 120) -> str:
    """사진(base64, JPG/PNG) + 지시 → 글 답"""
    if PROVIDER == "bedrock":
        raw = base64.b64decode(image_b64)
        fmt = "png" if raw.startswith(b"\x89PNG") else "jpeg"
        return _converse([{"image": {"format": fmt, "source": {"bytes": raw}}}, {"text": prompt}], None, max_tokens)
    try:
        res = httpx.post(f"{OLLAMA_URL}/api/generate", timeout=timeout, json={
            "model": VISION_MODEL, "prompt": prompt, "images": [image_b64], "stream": False,
            "options": {"temperature": 0, "num_predict": max_tokens},
        })
        res.raise_for_status()
        return res.json()["response"]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise LLMError(str(exc)) from exc


def health() -> dict:
    """관리자 화면용 상태. Bedrock 은 답을 만들지 않고(돈이 들어서) 설정만 보여 줘요"""
    if PROVIDER == "bedrock":
        missing = [k for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY") if not os.getenv(k)]
        if missing:
            return {"state": "down", "detail": f"Bedrock 키가 없어요: {', '.join(missing)}"}
        return {"state": "ok", "model": BEDROCK_MODEL, "provider": f"bedrock ({AWS_REGION})"}
    return None  # Ollama 는 admin.py 의 자세한 검사를 그대로 써요
