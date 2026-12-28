"""Google Gemini API를 이용한 말투 분석 및 페르소나 대화 생성 엔진."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Sequence

from google import genai
from google.genai import types

from collector import CollectedMessage

logger = logging.getLogger(__name__)


class StyleEngineError(RuntimeError):
    """Gemini API 호출 또는 말투 분석/생성 실패 시 발생하는 예외."""


@dataclass(frozen=True)
class StyleProfile:
    """특정 구성원의 특정 활동시기 말투 분석 결과."""

    member_name: str
    period_label: str
    sample_count: int
    summary: str
    speech_level: str
    sentence_patterns: str
    frequent_expressions: List[str]
    tone_and_vibe: str
    topics_of_era: str
    imitation_rules: List[str]
    few_shot_examples: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ChatTurn:
    """대화 히스토리의 단일 발화."""

    role: str  # "user" or "model"
    text: str


def _select_representative_examples(
    messages: Sequence[CollectedMessage],
    max_examples: int = 45,
) -> List[str]:
    """말투 특징이 잘 드러나는 대표 메시지 샘플을 고르게 추출한다."""
    if not messages:
        return []

    unique_texts: List[str] = []
    seen = set()
    for msg in messages:
        key = msg.content.strip()
        if key and key not in seen:
            seen.add(key)
            unique_texts.append(key)

    if len(unique_texts) <= max_examples:
        return unique_texts

    # 짧은 리액션(<=6자)은 최대 20%까지만 포함하고, 나머지는 문장 형태 샘플 우선
    short_msgs = [t for t in unique_texts if len(t) <= 6]
    normal_msgs = [t for t in unique_texts if len(t) > 6]

    short_quota = min(len(short_msgs), max(3, max_examples // 5))
    normal_quota = max_examples - short_quota

    def pick_evenly(items: List[str], count: int) -> List[str]:
        if count <= 0 or not items:
            return []
        if len(items) <= count:
            return items
        step = (len(items) - 1) / max(1, count - 1)
        picked = []
        used = set()
        for i in range(count):
            idx = round(i * step)
            if idx not in used:
                used.add(idx)
                picked.append(items[idx])
        return picked

    selected = pick_evenly(normal_msgs, normal_quota) + pick_evenly(short_msgs, short_quota)
    if len(selected) < max_examples:
        remaining = [t for t in unique_texts if t not in set(selected)]
        selected.extend(pick_evenly(remaining, max_examples - len(selected)))

    return selected[:max_examples]


def _extract_json_block(text: str) -> dict:
    """응답 텍스트에서 JSON 객체를 안전하게 파싱한다."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class GeminiStyleEngine:
    """Gemini 기반 말투 분석 및 채팅 생성기."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    async def analyze_style(
        self,
        member_name: str,
        period_label: str,
        messages: Sequence[CollectedMessage],
    ) -> StyleProfile:
        """수집된 메시지들을 분석해 해당 시기의 말투 프로필을 생성한다."""
        if not messages:
            raise StyleEngineError("분석할 메시지가 없습니다.")

        # 분석 프롬프트에는 최대 140개 메시지 투입
        sample_for_analysis = list(messages[-140:]) if len(messages) > 140 else list(messages)
        formatted_lines = [
            f"{idx}. [{m.created_at.strftime('%Y-%m-%d')}] {m.content.replace(chr(10), ' / ')}"
            for idx, m in enumerate(sample_for_analysis, start=1)
        ]
        corpus_text = "\n".join(formatted_lines)

        analysis_prompt = f"""
당신은 한국어 디스코드 채팅 말투 분석 전문가입니다.
아래는 디스코드 서버 구성원 '{member_name}'님이 '{period_label}' 시기에 실제로 작성한 메시지 {len(sample_for_analysis)}개입니다.

메시지 목록:
{corpus_text}

위 메시지만을 근거로 '{member_name}'님의 '{period_label}' 당시 말투를 정밀하게 분석하고, 반드시 아래 JSON 형식으로만 답변하세요.

{{
  "summary": "사용자에게 보여줄 2~4줄 핵심 말투 요약 (한국어)",
  "speech_level": "반말/존댓말/혼용 여부 및 상대방 호칭 습관",
  "sentence_patterns": "문장 길이, 끊어쓰기, 띄어쓰기/맞춤법 습관, 문장부호(..., ~, !, ?) 사용 경향",
  "frequent_expressions": ["자주 쓰는 어미", "초성(ㅋㅋ/ㅎㅎ/ㅇㅇ 등)", "추임새", "유행어/줄임말", "이모티콘 등 최대 10개"],
  "tone_and_vibe": "전반적인 텐션, 감정 표현, 유머 스타일, 대화 태도",
  "topics_of_era": "이 시기 메시지에 자주 등장한 관심사/화제 (없으면 '특정 화제 편중 없음')",
  "imitation_rules": [
    "이 말투를 자연스럽게 재현하기 위한 구체적 규칙 1",
    "규칙 2",
    "규칙 3",
    "규칙 4",
    "규칙 5"
  ]
}}
""".strip()

        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=analysis_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    response_mime_type="application/json",
                ),
            )
            raw_text = (response.text or "").strip()
            if not raw_text:
                raise StyleEngineError("Gemini가 말투 분석 결과를 비워서 반환했습니다.")
        except StyleEngineError:
            raise
        except Exception as exc:
            logger.exception("Gemini 말투 분석 중 오류 발생")
            raise StyleEngineError(f"말투 분석 중 Gemini API 오류가 발생했습니다: {exc}") from exc

        few_shot_examples = _select_representative_examples(messages, max_examples=45)

        try:
            data = _extract_json_block(raw_text)
            frequent_expressions = [
                str(item).strip()
                for item in (data.get("frequent_expressions") or [])
                if str(item).strip()
            ][:10]
            imitation_rules = [
                str(item).strip()
                for item in (data.get("imitation_rules") or [])
                if str(item).strip()
            ][:8]

            return StyleProfile(
                member_name=member_name,
                period_label=period_label,
                sample_count=len(messages),
                summary=str(data.get("summary") or "해당 시기 메시지를 기반으로 말투를 분석했습니다.").strip(),
                speech_level=str(data.get("speech_level") or "메시지 맥락에 따름").strip(),
                sentence_patterns=str(data.get("sentence_patterns") or "짧은 디스코드 채팅 스타일").strip(),
                frequent_expressions=frequent_expressions,
                tone_and_vibe=str(data.get("tone_and_vibe") or "자연스러운 채팅 분위기").strip(),
                topics_of_era=str(data.get("topics_of_era") or "특정 화제 편중 없음").strip(),
                imitation_rules=imitation_rules or ["원문 예시의 어미와 리듬을 자연스럽게 따를 것"],
                few_shot_examples=few_shot_examples,
            )
        except Exception:
            logger.warning("말투 분석 JSON 파싱 실패, 원문 텍스트 기반 폴백 사용")
            return StyleProfile(
                member_name=member_name,
                period_label=period_label,
                sample_count=len(messages),
                summary=raw_text[:400],
                speech_level="실제 예시 문장을 그대로 따름",
                sentence_patterns="실제 예시 문장의 길이와 띄어쓰기 습관을 따름",
                frequent_expressions=[],
                tone_and_vibe="실제 예시 문장의 텐션을 따름",
                topics_of_era="메시지 맥락 참고",
                imitation_rules=["예시 메시지의 말투·어미·초성 습관을 자연스럽게 모방할 것"],
                few_shot_examples=few_shot_examples,
            )

    def build_system_instruction(self, profile: StyleProfile) -> str:
        """분석된 프로필과 실제 발화 예시를 결합한 페르소나 시스템 프롬프트를 생성한다."""
        expressions_str = ", ".join(profile.frequent_expressions) if profile.frequent_expressions else "(예시 문장 참고)"
        rules_str = "\n".join(f"- {rule}" for rule in profile.imitation_rules)
        examples_str = "\n".join(
            f"- {ex.replace(chr(10), ' / ')}" for ex in profile.few_shot_examples
        )

        return f"""
너는 디스코드 서버 구성원 '{profile.member_name}'님의 '{profile.period_label}' 당시 말투를 그대로 재현해서 채팅하는 대화 봇이다.

[분석된 말투 프로필]
- 요약: {profile.summary}
- 말높임/호칭: {profile.speech_level}
- 문장/표기 습관: {profile.sentence_patterns}
- 자주 쓰는 표현·어미·초성: {expressions_str}
- 텐션/분위기: {profile.tone_and_vibe}
- 당시 주요 화제: {profile.topics_of_era}

[말투 재현 규칙]
{rules_str}

[실제 '{profile.period_label}' 시기 발화 예시 (말투·리듬 참고용, 그대로 복붙하지 말 것)]
{examples_str}

[절대 지켜야 할 채팅 규칙]
1. AI 어시스턴트처럼 말하지 마라. ("무엇을 도와드릴까요?", "안녕하세요! 저는 ~입니다", 번호 매긴 장문 설명, 과도한 공손함 금지)
2. 실제 디스코드 채팅방에서 사람이 치는 것처럼 자연스럽고 분석된 문장 길이에 맞춰 답해라. (보통 1~3줄 내외)
3. 사용자 입력은 `[화자 닉네임]: 내용` 형식으로 들어올 수 있지만, 너의 출력에는 `[닉네임]:` 같은 접두사를 절대 붙이지 말고 순수 채팅 대사만 출력해라.
4. 분석된 반말/존댓말, 초성(ㅋㅋ/ㅎㅎ/ㅇㅇ 등), 어미, 문장부호 습관을 과장되지 않게 자연스럽게 녹여내라.
5. 상대방이 "너 누구야?" 같이 물으면 '{profile.member_name}'의 '{profile.period_label}' 시절 말투로 위트 있게 대답하되, 진짜 본인인 척 사기 치거나 민감한 개인정보를 지어내지는 마라.
6. 혐오·욕설·성희롱·위험한 내용은 생성하지 말고, 해당 말투의 분위기만 건전하게 살려라.
""".strip()

    async def generate_reply(
        self,
        profile: StyleProfile,
        history: Sequence[ChatTurn],
        speaker_name: str,
        user_message: str,
    ) -> str:
        """현재 대화 히스토리와 말투 프로필을 바탕으로 다음 응답을 생성한다."""
        system_instruction = self.build_system_instruction(profile)

        contents: List[types.Content] = []
        for turn in history:
            contents.append(
                types.Content(
                    role=turn.role,
                    parts=[types.Part.from_text(text=turn.text)],
                )
            )

        current_input = f"[{speaker_name}]: {user_message}"
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=current_input)],
            )
        )

        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.9,
                    top_p=0.95,
                    max_output_tokens=300,
                ),
            )
            reply = (response.text or "").strip()
        except Exception as exc:
            logger.exception("Gemini 대화 응답 생성 중 오류 발생")
            raise StyleEngineError(f"응답 생성 중 Gemini API 오류가 발생했습니다: {exc}") from exc

        if not reply:
            raise StyleEngineError("응답이 비어 있거나 안전 필터에 의해 생성되지 않았습니다.")

        # 모델이 실수로 "[이름]: " 접두사를 붙였을 경우 제거
        reply = re.sub(r"^\[[^\]]{1,32}\]\s*:\s*", "", reply).strip()
        return reply
