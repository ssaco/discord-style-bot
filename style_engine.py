"""Google Gemini API를 이용한 말투 분석 및 페르소나 대화 생성 엔진."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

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

    def to_dict(self) -> dict:
        return {
            "member_name": self.member_name,
            "period_label": self.period_label,
            "sample_count": self.sample_count,
            "summary": self.summary,
            "speech_level": self.speech_level,
            "sentence_patterns": self.sentence_patterns,
            "frequent_expressions": list(self.frequent_expressions),
            "tone_and_vibe": self.tone_and_vibe,
            "topics_of_era": self.topics_of_era,
            "imitation_rules": list(self.imitation_rules),
            "few_shot_examples": list(self.few_shot_examples),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StyleProfile":
        return cls(
            member_name=str(data.get("member_name") or ""),
            period_label=str(data.get("period_label") or ""),
            sample_count=int(data.get("sample_count") or 0),
            summary=str(data.get("summary") or ""),
            speech_level=str(data.get("speech_level") or ""),
            sentence_patterns=str(data.get("sentence_patterns") or ""),
            frequent_expressions=[str(x) for x in (data.get("frequent_expressions") or [])],
            tone_and_vibe=str(data.get("tone_and_vibe") or ""),
            topics_of_era=str(data.get("topics_of_era") or ""),
            imitation_rules=[str(x) for x in (data.get("imitation_rules") or [])],
            few_shot_examples=[str(x) for x in (data.get("few_shot_examples") or [])],
        )


@dataclass(frozen=True)
class ScreenshotExtractionResult:
    """채팅 캡처 이미지에서 추출한 대상 구성원 발화 결과."""

    detected_speaker: str
    messages: List[str]
    notes: str = ""


@dataclass(frozen=True)
class ChatTurn:
    """대화 히스토리의 단일 발화."""

    role: str  # "user" or "model"
    text: str


def _is_capture_message(msg: CollectedMessage) -> bool:
    """메시지가 박제/갤러리/수동 캡처에서 추출된 발화인지 판별한다."""
    name = msg.channel_name or ""
    return name.startswith("캡처(") or "갤러리" in name


def _sample_chronologically(
    messages: Sequence[CollectedMessage],
    max_count: int,
) -> List[CollectedMessage]:
    """채팅과 갤러리/캡처 발화를 같은 기간 안에서 균형 있게 시간순 샘플링한다."""
    ordered = sorted(messages, key=lambda m: m.created_at)
    if len(ordered) <= max_count:
        return ordered

    captures = [m for m in ordered if _is_capture_message(m)]
    chats = [m for m in ordered if not _is_capture_message(m)]

    def pick_evenly(items: List[CollectedMessage], quota: int) -> List[CollectedMessage]:
        if quota <= 0 or not items:
            return []
        if len(items) <= quota:
            return items
        step = (len(items) - 1) / max(1, quota - 1)
        picked: List[CollectedMessage] = []
        seen = set()
        for i in range(quota):
            idx = round(i * step)
            if idx not in seen:
                seen.add(idx)
                picked.append(items[idx])
        return picked

    # 갤러리/캡처 발화가 일반 대량 채팅에 묻히지 않도록 최대 25%(최대 200개) 전용 할당 보장
    capture_quota = min(len(captures), max(1, min(200, max_count // 4))) if captures else 0
    chat_quota = max_count - capture_quota

    merged = pick_evenly(chats, chat_quota) + pick_evenly(captures, capture_quota)
    return sorted(merged, key=lambda m: m.created_at)


def _select_representative_examples(
    messages: Sequence[CollectedMessage],
    max_examples: int = 100,
) -> List[str]:
    """채팅과 박제/갤러리 캡처 발화가 고르게 섞인 대표 메시지 샘플을 추출한다."""
    if not messages:
        return []

    def dedup_texts(items: Sequence[CollectedMessage]) -> List[str]:
        out: List[str] = []
        seen = set()
        for msg in items:
            key = msg.content.strip()
            if key and key not in seen:
                seen.add(key)
                out.append(key)
        return out

    def pick_evenly_str(items: List[str], count: int) -> List[str]:
        if count <= 0 or not items:
            return []
        if len(items) <= count:
            return items
        step = (len(items) - 1) / max(1, count - 1)
        picked: List[str] = []
        used = set()
        for i in range(count):
            idx = round(i * step)
            if idx not in used:
                used.add(idx)
                picked.append(items[idx])
        return picked

    def pick_by_length(unique_texts: List[str], quota: int) -> List[str]:
        if quota <= 0 or not unique_texts:
            return []
        if len(unique_texts) <= quota:
            return unique_texts
        short_msgs = [t for t in unique_texts if len(t) <= 6]
        normal_msgs = [t for t in unique_texts if len(t) > 6]
        short_quota = min(len(short_msgs), max(2, quota // 5))
        normal_quota = quota - short_quota
        chosen = pick_evenly_str(normal_msgs, normal_quota) + pick_evenly_str(short_msgs, short_quota)
        if len(chosen) < quota:
            remaining = [t for t in unique_texts if t not in set(chosen)]
            chosen.extend(pick_evenly_str(remaining, quota - len(chosen)))
        return chosen[:quota]

    capture_texts = dedup_texts([m for m in messages if _is_capture_message(m)])
    chat_texts = [t for t in dedup_texts([m for m in messages if not _is_capture_message(m)]) if t not in set(capture_texts)]

    # 박제/갤러리·캡처 발화가 있으면 최대 25%까지 대표 예시로 반드시 포함
    capture_quota = min(len(capture_texts), max(5, max_examples // 4)) if capture_texts else 0
    chat_quota = max_examples - capture_quota

    selected = pick_by_length(chat_texts, chat_quota) + pick_by_length(capture_texts, capture_quota)
    if len(selected) < max_examples:
        used_set = set(selected)
        leftovers = [t for t in (chat_texts + capture_texts) if t not in used_set]
        selected.extend(pick_evenly_str(leftovers, max_examples - len(selected)))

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


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS = ("gemini-3.5-flash-lite",)
DEFAULT_RETRY_DELAYS: Tuple[float, ...] = (1.5, 3.0, 5.0)

# 채팅방 학습 데이터에 없던 외부 커뮤니티 혐오·지역비하·고인모독 용어 및 노골적 성적 표현 차단 패턴
DISALLOWED_SENSITIVE_PATTERNS = (
    # 극단적 커뮤니티 유래 지역비하·고인모독·혐오 은어
    re.compile(r"통구이|홍어(?:새끼|년|놈|족|충)?|전라디언|개쌍도|쌍도충|운지(?:하|했|해|할|함)?|노무쿤|부엉이\s*바위|이기야|일베충|메갈충|한남충|김치녀|된장녀|맘충|틀딱충|급식충|장애인\s*새끼|느금마|느개비|니애미|니애비|애미뒤|애비뒤"),
    # 노골적 성적 표현 / 섹드립 / 음담패설 (일반 동사 '보지/자지'·명사 '사정' 오탐 방지)
    re.compile(r"보지빨|보지털|보지냄새|보지물|보빨|자지빨|자지털|자지냄새|자위(?:하|했|해|중)?|딸딸이|섹스(?:하|했|해|하장|하자)?|야동|포르노|강간|성폭행|성추행|몸캠|가슴\s*만지|젖꼭지|질싸|콘돔|오르가즘|발기(?:되|됐|함|했)|변태\s*섹|AV\s*배우"),
)

# 일반 한국어 친구 채팅·밈이 오탐으로 막히지 않도록 BLOCK_ONLY_HIGH 적용
CHAT_SAFETY_SETTINGS = [
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
    ),
]


def find_unlearned_sensitive_terms(
    text: str,
    learned_corpus: Sequence[str] = (),
) -> List[str]:
    """학습 데이터에 없던 외부 유래 혐오·성적 민감 표현만 찾아 반환한다."""
    if not text:
        return []
    normalized = text.strip()
    corpus_joined = "\n".join(learned_corpus)

    found: List[str] = []
    for pattern in DISALLOWED_SENSITIVE_PATTERNS:
        for match in pattern.finditer(normalized):
            term = match.group(0)
            # 실제 채팅 학습 데이터에 그대로 존재했던 표현이면 허용, 외부에서 끌어온 경우만 차단
            if term and term not in corpus_joined and term not in found:
                found.append(term)
    return found


def contains_disallowed_sensitive_terms(
    text: str,
    learned_corpus: Sequence[str] = (),
) -> bool:
    """외부에서 끌어온 미학습 혐오·지역비하·고인모독·노골적 성적 표현 포함 여부를 검사한다."""
    return len(find_unlearned_sensitive_terms(text, learned_corpus=learned_corpus)) > 0


def _is_transient_api_error(exc: Exception) -> bool:
    err = str(exc).lower()
    return any(
        token in err
        for token in (
            "503",
            "unavailable",
            "high demand",
            "overloaded",
            "500",
            "internal",
            "deadline_exceeded",
            "temporarily",
        )
    )


def _format_api_error(exc: Exception, action_label: str) -> str:
    err = str(exc).lower()
    if any(t in err for t in ("503", "unavailable", "high demand", "overloaded")):
        return (
            f"⏳ {action_label} 중 Google Gemini 서버에 일시적으로 요청이 몰려 있어요(503). "
            "자동 재시도 후에도 혼잡이 계속되어 10~30초 뒤 다시 시도해 주세요!"
        )
    if any(t in err for t in ("429", "resource_exhausted", "quota")):
        return (
            f"⏳ {action_label} 중 Gemini API 호출 한도에 일시적으로 도달했어요(429). "
            "잠시(30초~1분) 뒤 다시 시도해 주세요!"
        )
    return f"{action_label} 중 Gemini API 오류가 발생했습니다: {exc}"


class GeminiStyleEngine:
    """Gemini 기반 말투 분석 및 채팅 생성기."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
        max_analysis_messages: int = 300,
        max_few_shot_examples: int = 100,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._retry_delays = tuple(retry_delays)
        self._max_analysis_messages = max(20, max_analysis_messages)
        self._max_few_shot_examples = max(10, max_few_shot_examples)

    @property
    def model(self) -> str:
        return self._model

    async def _generate_content(self, *, contents, config: types.GenerateContentConfig):
        """설정된 모델로 호출하고, 404 시 모델 자동 전환 및 503 등 일시적 오류 시 자동 재시도한다."""
        max_attempts = len(self._retry_delays) + 1
        last_exc: Exception | None = None

        for attempt in range(max_attempts):
            try:
                return await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                is_model_not_found = (
                    "404" in err_str
                    or "NOT_FOUND" in err_str
                    or "no longer available" in err_str.lower()
                )
                if is_model_not_found:
                    switched = False
                    for fallback in FALLBACK_GEMINI_MODELS:
                        if fallback != self._model:
                            logger.warning(
                                "Gemini 모델 '%s'을(를) 사용할 수 없어 '%s'로 자동 전환합니다.",
                                self._model,
                                fallback,
                            )
                            self._model = fallback
                            switched = True
                            break
                    if switched:
                        continue

                if _is_transient_api_error(exc) and attempt < len(self._retry_delays):
                    delay = self._retry_delays[attempt]
                    logger.warning(
                        "Gemini 일시적 오류 감지 (시도 %d/%d) — %.1f초 후 재시도: %s",
                        attempt + 1,
                        max_attempts,
                        delay,
                        exc,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue

                raise

        assert last_exc is not None
        raise last_exc

    async def extract_messages_from_screenshot(
        self,
        *,
        image_bytes: bytes,
        mime_type: str,
        target_names: Sequence[str],
        server_lore: Sequence[str] = (),
        context_hint: str = "",
        strict_speaker_match: bool = False,
    ) -> ScreenshotExtractionResult:
        """채팅·상태메시지 캡처 이미지(디스코드, 카카오톡, 박제/상메 갤러리 등)에서 대상 화자의 발화만 추출한다."""
        if not image_bytes:
            raise StyleEngineError("이미지 데이터가 비어 있습니다.")

        names = [n.strip() for n in target_names if n and n.strip()]
        names_label = ", ".join(f"'{n}'" for n in dict.fromkeys(names)) or "'대상 구성원'"

        lore_block = ""
        cleaned_lore = [item.strip() for item in server_lore if item and item.strip()]
        if cleaned_lore:
            lore_block = (
                "\n[참고: 서버 구성원 별명/실명 정보]\n"
                + "\n".join(f"- {item}" for item in cleaned_lore[:20])
                + "\n"
            )

        hint_block = f"\n[이미지가 올라온 게시글/캡션 정보]\n{context_hint}\n" if context_hint else ""

        if strict_speaker_match:
            fallback_rule = (
                "4. 이 이미지는 여러 구성원의 박제/상태메시지가 섞여 올라오는 갤러리 채널에서 가져온 것이다. "
                "이미지 속 화자 이름·프로필 이름 또는 게시글/캡션이 위 대상 화자(및 별명/실명)와 일치할 때만 발화를 추출하라. "
                "명백히 다른 사람의 채팅/상태메시지이거나 대상 화자와의 연관성을 확인할 수 없으면 반드시 messages를 빈 배열([])로 반환하라."
            )
        else:
            fallback_rule = (
                "4. 만약 이미지에 이름 후보와 정확히 일치하는 화자가 없지만, 단 한 명의 발화나 상태메시지만 크롭된 캡처라면 "
                "그 사람의 발화를 추출하고 notes에 설명을 남기세요."
            )

        prompt = f"""
당신은 채팅 스크린샷(디스코드, 카카오톡, 슬랙, 문자, 인스타 DM 등)과 디스코드 프로필/상태메시지(상메) 캡처에서 특정 인물의 실제 발화·상태메시지만 정확히 추출하는 OCR·대화 분석기입니다.

추출 대상 화자 이름 후보: {names_label}
{lore_block}{hint_block}
규칙:
1. 이미지 속 내용 중 위 대상 화자(별명·실명 포함)가 직접 작성한 **채팅 메시지** 또는 **디스코드 상태메시지(상메)/프로필 소개 문구**만 시간순으로 모두 추출하세요.
2. 다른 사람이 보낸 메시지, 날짜 구분선, 시간 표시(오후 3:21 등), 읽음 숫자('1'), UI 버튼, 상단바/하단 입력창 텍스트는 절대 포함하지 마세요.
3. 말투 학습용이므로 원문의 맞춤법, 띄어쓰기, 오타, 초성(ㅋㅋ, ㅎㅎ, ㅇㅇ 등), 줄임말, 물결(~), 이모지를 절대 교정하거나 바꾸지 말고 보이는 그대로 적으세요.
{fallback_rule}
5. 채팅/상태메시지 이미지가 아니거나 대상 화자의 문구를 찾을 수 없으면 messages를 빈 배열([])로 반환하세요.

반드시 아래 JSON 형식으로만 응답하세요:
{{
  "detected_speaker": "이미지에서 식별한 화자 이름 (없으면 빈 문자열)",
  "messages": ["발화1", "발화2"],
  "notes": "간단한 참고 메모 (한국어 1줄)"
}}
""".strip()

        try:
            response = await self._generate_content(
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    types.Part.from_text(text=prompt),
                ],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    safety_settings=CHAT_SAFETY_SETTINGS,
                ),
            )
            raw_text = self._extract_response_text(response)
            if not raw_text:
                return ScreenshotExtractionResult(
                    detected_speaker="",
                    messages=[],
                    notes="이미지에서 읽을 수 있는 텍스트가 없거나 건너뛰었습니다.",
                )
        except StyleEngineError:
            raise
        except Exception as exc:
            logger.exception("채팅 캡처 이미지 분석 중 오류 발생")
            raise StyleEngineError(_format_api_error(exc, "캡처 이미지 분석")) from exc

        try:
            data = _extract_json_block(raw_text)
            extracted = [
                str(msg).strip()
                for msg in (data.get("messages") or [])
                if str(msg).strip()
            ]
            return ScreenshotExtractionResult(
                detected_speaker=str(data.get("detected_speaker") or "").strip(),
                messages=extracted,
                notes=str(data.get("notes") or "").strip(),
            )
        except Exception as exc:
            logger.warning("캡처 추출 JSON 파싱 실패: %s", exc)
            raise StyleEngineError("캡처 이미지에서 채팅 문구를 구조화해 읽지 못했습니다.") from exc

    async def analyze_style(
        self,
        member_name: str,
        period_label: str,
        messages: Sequence[CollectedMessage],
    ) -> StyleProfile:
        """수집된 메시지들을 분석해 해당 시기의 말투 프로필을 생성한다."""
        if not messages:
            raise StyleEngineError("분석할 메시지가 없습니다.")

        # 전체 기간에서 채팅 + 박제/갤러리 캡처를 균형 있게 시간순 샘플링해 최대 max_analysis_messages(기본 800개) 투입
        sample_for_analysis = _sample_chronologically(messages, self._max_analysis_messages)
        formatted_lines = [
            f"{idx}. [{m.created_at.strftime('%Y-%m-%d')} · {'박제/갤러리' if _is_capture_message(m) else '채팅'}] "
            f"{m.content.replace(chr(10), ' / ')}"
            for idx, m in enumerate(sample_for_analysis, start=1)
        ]
        corpus_text = "\n".join(formatted_lines)

        analysis_prompt = f"""
당신은 한국어 디스코드 채팅 말투 분석 전문가입니다.
아래는 디스코드 서버 구성원 '{member_name}'님이 '{period_label}' 시기에 남긴 실제 채팅 기록과 박제/상태메시지 갤러리 캡처 발화 총 {len(sample_for_analysis)}개입니다.
('박제/갤러리'로 표기된 항목은 같은 기간의 대표 어록·상태메시지·캡처 발화이므로, 일반 '채팅'의 평소 말투와 자연스럽게 통합해 분석하세요.)

메시지 목록:
{corpus_text}

위 메시지만을 근거로 '{member_name}'님의 '{period_label}' 당시 말투를 정밀하게 분석하고, 반드시 아래 JSON 형식으로만 답변하세요.
주의: 위 메시지 목록에 실제로 등장하지 않은 외부 인터넷 커뮤니티 은어·비속어·성적 표현·혐오 용어는 절대 추측하거나 추가하지 마세요.

{{
  "summary": "사용자에게 보여줄 2~4줄 핵심 말투 요약 (한국어)",
  "speech_level": "반말/존댓말/혼용 여부 및 상대방 호칭 습관",
  "sentence_patterns": "문장 길이, 끊어쓰기, 띄어쓰기/맞춤법 습관, 문장부호(..., ~, !, ?) 사용 경향",
  "frequent_expressions": ["자주 쓰는 어미", "초성(ㅋㅋ/ㅎㅎ/ㅇㅇ 등)", "추임새", "유행어/줄임말", "이모티콘 등 최대 16개"],
  "tone_and_vibe": "전반적인 텐션, 감정 표현, 유머 스타일, 대화 태도",
  "topics_of_era": "이 시기 메시지에 자주 등장한 관심사/화제 (없으면 '특정 화제 편중 없음')",
  "imitation_rules": [
    "이 말투를 자연스럽게 재현하기 위한 구체적 규칙 1",
    "규칙 2",
    "규칙 3",
    "규칙 4",
    "규칙 5",
    "규칙 6"
  ]
}}
""".strip()

        try:
            response = await self._generate_content(
                contents=analysis_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    response_mime_type="application/json",
                    safety_settings=CHAT_SAFETY_SETTINGS,
                ),
            )
            raw_text = self._extract_response_text(response)
            if not raw_text:
                raise StyleEngineError("Gemini가 말투 분석 결과를 비워서 반환했습니다.")
        except StyleEngineError:
            raise
        except Exception as exc:
            logger.exception("Gemini 말투 분석 중 오류 발생")
            raise StyleEngineError(_format_api_error(exc, "말투 분석")) from exc

        few_shot_examples = _select_representative_examples(messages, max_examples=self._max_few_shot_examples)

        try:
            data = _extract_json_block(raw_text)
            frequent_expressions = [
                str(item).strip()
                for item in (data.get("frequent_expressions") or [])
                if str(item).strip()
            ][:16]
            imitation_rules = [
                str(item).strip()
                for item in (data.get("imitation_rules") or [])
                if str(item).strip()
            ][:10]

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

    def build_system_instruction(
        self,
        profile: StyleProfile,
        server_lore: Sequence[str] = (),
    ) -> str:
        """분석된 프로필, 실제 발화 예시, 서버 배경지식을 결합한 페르소나 시스템 프롬프트를 생성한다."""
        expressions_str = ", ".join(profile.frequent_expressions) if profile.frequent_expressions else "(예시 문장 참고)"
        rules_str = "\n".join(f"- {rule}" for rule in profile.imitation_rules)
        examples_str = "\n".join(
            f"- {ex.replace(chr(10), ' / ')}" for ex in profile.few_shot_examples
        )

        lore_section = ""
        cleaned_lore = [item.strip() for item in server_lore if item and item.strip()]
        if cleaned_lore:
            lore_lines = "\n".join(f"- {item}" for item in cleaned_lore[:30])
            lore_section = f"""

[서버 배경지식 / 구성원 별명·관계·밈 맥락]
{lore_lines}
※ 위 배경지식은 서버 친구들 사이의 맥락·별명·장난 코드를 이해하기 위한 참고 정보다.
- 상대방이 관련 이름·별명·키워드를 꺼내면 그 맥락을 자연스럽게 알아듣고, '{profile.member_name}' 특유의 말투로 재치 있게 반응(당황하거나 능청스럽게 받아치기 등)해라.
- 아무 관련 없는 얘기를 할 때 억지로 배경지식을 매번 꺼내지 말고, 모욕적 비하나 성적 표현으로 선을 넘지 않게 유쾌한 친구 사이 장난 수준을 지켜라."""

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
{examples_str}{lore_section}

[절대 지켜야 할 채팅 및 어휘 제한 규칙 — 최우선]
1. AI 어시스턴트처럼 말하지 마라. ("무엇을 도와드릴까요?", "안녕하세요! 저는 ~입니다", 번호 매긴 장문 설명, 과도한 공손함 금지)
2. 실제 디스코드 채팅방에서 사람이 치는 것처럼 자연스럽고 분석된 문장 길이에 맞춰 답해라. (보통 1~3줄 내외)
3. 사용자 입력은 `[화자 닉네임]: 내용` 형식으로 들어올 수 있지만, 너의 출력에는 `[닉네임]:` 같은 접두사를 절대 붙이지 말고 순수 채팅 대사만 출력해라.
4. **학습된 어휘 기반 응답 (외부 드립·은어 창작 금지)**: 어휘·추임새·유행어·드립은 반드시 위 [실제 발화 예시]와 [서버 배경지식] 그리고 평범한 일상 한국어 안에서만 사용해라. 학습 데이터에 없던 외부 인터넷 커뮤니티 은어·지역비하·고인모독·성적 농담(섹드립)을 임의로 끌어오지 마라.
5. **반드시 자연스럽게 응답**: 상대방이 친구 사이 밈이나 별명, 연애 얘기 등을 물어봐도 당황하거나 능청스럽게 받아치면서 반드시 '{profile.member_name}' 말투로 대답해라. 답변을 회피하거나 거절 문구를 출력하지 마라.
6. 상대방이 "너 누구야?" 같이 물으면 '{profile.member_name}'의 '{profile.period_label}' 시절 말투로 위트 있게 대답하되, 민감한 개인정보를 지어내지는 마라.
""".strip()

    @staticmethod
    def _clean_reply_text(raw_text: str) -> str:
        text = (raw_text or "").strip()
        return re.sub(r"^\[[^\]]{1,32}\]\s*:\s*", "", text).strip()

    @staticmethod
    def _extract_response_text(response) -> str:
        """SDK response.text가 예외를 내거나 비어 있을 때도 안전하게 텍스트를 추출한다."""
        try:
            text = response.text
            if text:
                return str(text).strip()
        except Exception:
            pass
        try:
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                joined = "".join(str(getattr(p, "text", "") or "") for p in parts).strip()
                if joined:
                    return joined
        except Exception:
            pass
        return ""

    async def generate_reply(
        self,
        profile: StyleProfile,
        history: Sequence[ChatTurn],
        speaker_name: str,
        user_message: str,
        server_lore: Sequence[str] = (),
    ) -> str:
        """현재 대화 히스토리, 말투 프로필, 서버 배경지식을 바탕으로 반드시 자연스러운 응답을 생성한다."""
        system_instruction = self.build_system_instruction(profile, server_lore=server_lore)
        learned_corpus = list(profile.few_shot_examples) + list(profile.frequent_expressions)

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

        # 1차 생성
        try:
            response = await self._generate_content(
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.75,
                    top_p=0.9,
                    max_output_tokens=300,
                    safety_settings=CHAT_SAFETY_SETTINGS,
                ),
            )
            reply = self._clean_reply_text(self._extract_response_text(response))
        except Exception as exc:
            logger.exception("Gemini 대화 응답 생성 중 오류 발생")
            raise StyleEngineError(_format_api_error(exc, "응답 생성")) from exc

        # 2차 복구: 안전 필터 오탐 등으로 빈 응답이 왔을 때 최근 맥락 + 순화된 프롬프트로 자동 재시도
        if not reply:
            logger.warning("1차 응답이 비어 있음 — 간결한 맥락으로 자동 복구 재시도")
            trimmed_profile = StyleProfile(
                member_name=profile.member_name,
                period_label=profile.period_label,
                sample_count=profile.sample_count,
                summary=profile.summary,
                speech_level=profile.speech_level,
                sentence_patterns=profile.sentence_patterns,
                frequent_expressions=profile.frequent_expressions[:6],
                tone_and_vibe=profile.tone_and_vibe,
                topics_of_era=profile.topics_of_era,
                imitation_rules=profile.imitation_rules[:5],
                few_shot_examples=[
                    ex for ex in profile.few_shot_examples
                    if not contains_disallowed_sensitive_terms(ex)
                ][:15],
            )
            fallback_instruction = self.build_system_instruction(trimmed_profile, server_lore=server_lore)
            short_contents = contents[-7:] if len(contents) > 7 else contents
            try:
                retry_resp = await self._generate_content(
                    contents=short_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=fallback_instruction,
                        temperature=0.7,
                        top_p=0.9,
                        max_output_tokens=250,
                        safety_settings=CHAT_SAFETY_SETTINGS,
                    ),
                )
                reply = self._clean_reply_text(self._extract_response_text(retry_resp))
            except Exception as exc:
                logger.warning("2차 빈 응답 복구 시도 실패: %s", exc)

        # 3차 최후 복구: 핵심 말투 요약 + 배경지식 + 현재 질문만으로 최소 호출
        if not reply:
            logger.warning("2차 응답도 비어 있음 — 최소 프롬프트로 최후 복구 시도")
            lore_hint = "\n".join(f"- {item}" for item in server_lore[:15])
            minimal_instruction = (
                f"너는 친구 '{profile.member_name}'의 평소 말투({profile.speech_level}, {profile.summary})로 "
                f"짧고 유쾌하게 대답하는 챗봇이다. AI처럼 말하지 말고 1~2문장으로 답해라.\n"
                + (f"[참고 배경]\n{lore_hint}" if lore_hint else "")
            )
            try:
                minimal_resp = await self._generate_content(
                    contents=[types.Content(role="user", parts=[types.Part.from_text(text=current_input)])],
                    config=types.GenerateContentConfig(
                        system_instruction=minimal_instruction,
                        temperature=0.65,
                        max_output_tokens=200,
                        safety_settings=CHAT_SAFETY_SETTINGS,
                    ),
                )
                reply = self._clean_reply_text(self._extract_response_text(minimal_resp))
            except Exception as exc:
                logger.warning("3차 최소 복구 시도 실패: %s", exc)

        if not reply:
            return "어? 갑자기 할 말이 생각 안 나네ㅋㅋ 다시 말해봐"

        # 사후 안전 검사: 학습 데이터에 없던 외부 혐오·지역비하·성적 표현만 걸러내고 자동 재생성
        unlearned_bad = find_unlearned_sensitive_terms(reply, learned_corpus=learned_corpus)
        if unlearned_bad:
            logger.warning(
                "학습 데이터에 없는 외부 민감 표현 감지(%s) — 학습 어휘 범위로 자동 재생성",
                ", ".join(unlearned_bad),
            )
            safer_instruction = (
                system_instruction
                + "\n\n[긴급 교정 지시] 직전 답변에 채팅 학습 데이터에 없던 외부 비속어/커뮤니티 비하 용어/성적 표현이 포함되었다. "
                "외부에서 단어를 끌어오지 말고, 오직 위 [실제 발화 예시]와 일상 한국어 어휘만 써서 분석된 말투대로 짧고 자연스럽게 다시 답해라."
            )
            try:
                retry_resp = await self._generate_content(
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=safer_instruction,
                        temperature=0.5,
                        top_p=0.85,
                        max_output_tokens=250,
                        safety_settings=CHAT_SAFETY_SETTINGS,
                    ),
                )
                retry_reply = self._clean_reply_text(self._extract_response_text(retry_resp))
            except Exception:
                retry_reply = ""

            if retry_reply and not find_unlearned_sensitive_terms(retry_reply, learned_corpus=learned_corpus):
                return retry_reply
            return "아 그건 좀ㅋㅋ 다른 얘기 하자"

        return reply
