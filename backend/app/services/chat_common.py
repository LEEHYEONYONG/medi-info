# ============================================================
# 파일명: chat_common.py
# 역할: AI 채팅에서 공통으로 사용하는 설정 및 AI 호출
#
# 주요 기능
# - 의약품 정보 항목 및 관련 항목 설정
# - 질문 위험도 및 추가 질문 설정
# - ollama_generate(): AI 모델 호출 (Ollama 또는 Bedrock, services/llm.py)
#
# 연관 파일: routes/chat.py, chat_analysis.py, chat_answer.py
# ============================================================

from fastapi import HTTPException

from . import llm


MODEL = llm.model_name()   # 관리자 화면에 보여 줄 모델 이름
SOURCE = "식품의약품안전처 e약은요"

DRUG_FIELDS = {
    "효능·효과": "efcy",
    "복용방법": "use_method",
    "복용 전 경고": "atpn_warn",
    "주의사항": "atpn",
    "상호작용": "intrc",
    "부작용": "se",
    "보관방법": "deposit",
}

RELATED_FIELDS = {
    "효능·효과": ["효능·효과", "복용 전 경고"],
    "복용방법": ["복용방법", "복용 전 경고", "주의사항"],
    "복용 전 경고": ["복용 전 경고", "주의사항"],
    "주의사항": ["복용 전 경고", "주의사항"],
    "상호작용": ["상호작용", "주의사항"],
    "부작용": ["부작용", "주의사항"],
    "보관방법": ["보관방법"],
}

RISKS = ("일반 질문", "개인 복용 질문", "위험 상황")

FOLLOWUPS = {
    "age": "복용할 사람은 몇 살인가요?",
    "purpose": "어떤 증상이나 목적으로 복용하려는 건가요?",
    "other": "복용하려는 상황을 조금 더 자세히 알려주시겠어요?",
}


def ollama_generate(
    prompt: str,
    timeout: float = 120,
    json_mode: bool = False,
) -> str:
    """AI 답 만들기. 이름은 예전 그대로지만 LLM_PROVIDER 에 따라 Ollama 또는 Bedrock 을 불러요 (services/llm.py)"""
    try:
        return llm.generate(prompt, timeout=timeout, json_mode=json_mode)
    except llm.LLMError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI 서버 응답을 확인할 수 없어요.",
        ) from exc
