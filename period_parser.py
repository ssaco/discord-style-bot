"""활동시기 문자열을 UTC 시간 범위로 변환하는 파서."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

KST = timezone(timedelta(hours=9))


@dataclass(frozen=True)
class ActivityPeriod:
    """파싱된 활동시기 범위 (UTC 기준)."""

    raw_input: str
    label: str
    start_utc: Optional[datetime]
    end_utc: Optional[datetime]
    cache_key: str = ""
    is_open_ended: bool = False

    def __post_init__(self) -> None:
        if not self.cache_key:
            start_key = self.start_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if self.start_utc else "START"
            end_key = self.end_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if self.end_utc else "END"
            object.__setattr__(self, "cache_key", f"RANGE:{start_key}..{end_key}")

    @property
    def after_utc(self) -> Optional[datetime]:
        """discord.py channel.history(after=...)에 넘길 시작 경계."""
        if self.start_utc is None:
            return None
        return self.start_utc - timedelta(microseconds=1)

    @property
    def before_utc(self) -> Optional[datetime]:
        """discord.py channel.history(before=...)에 넘길 종료 경계."""
        return self.end_utc

    def is_fixed_past(self, now_utc: Optional[datetime] = None) -> bool:
        """종료 시점이 이미 과거로 확정된 고정 기간인지 여부 (장기 캐싱 대상)."""
        if self.is_open_ended or self.end_utc is None:
            return False
        ref = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        return self.end_utc <= ref

    def overlaps(
        self,
        other_start_utc: Optional[datetime],
        other_end_utc: Optional[datetime],
    ) -> bool:
        """다른 UTC 시간 구간([start, end))과 겹치는지 판별한다."""
        # 한쪽이 끝없는 전체 기간이면 항상 겹침
        if self.start_utc is None and self.end_utc is None:
            return True
        if other_start_utc is None and other_end_utc is None:
            return True
        if self.end_utc is not None and other_start_utc is not None and self.end_utc <= other_start_utc:
            return False
        if other_end_utc is not None and self.start_utc is not None and other_end_utc <= self.start_utc:
            return False
        return True


class PeriodParseError(ValueError):
    """활동시기 문자열을 해석할 수 없을 때 발생하는 예외."""


def _month_end_exclusive(year: int, month: int) -> datetime:
    if month == 12:
        return datetime(year + 1, 1, 1, tzinfo=KST)
    return datetime(year, month + 1, 1, tzinfo=KST)


def _subtract_months(dt: datetime, months: int) -> datetime:
    total_months = dt.year * 12 + (dt.month - 1) - months
    year = total_months // 12
    month = total_months % 12 + 1
    day = min(dt.day, calendar.monthrange(year, month)[1])
    return dt.replace(year=year, month=month, day=day)


TRAILING_SCOPE_RE = re.compile(r"\s*(?:전체\s*기간|전체기간|전체|전부|모두|동안|기간|까지)\s*$")


def _strip_trailing_scope(text: str) -> str:
    """날짜/기간 뒤에 붙은 '전체', '전부', '동안', '까지' 같은 수식어를 제거한다."""
    stripped = TRAILING_SCOPE_RE.sub("", text).strip()
    return stripped if stripped else text.strip()


def _parse_single_token(token: str) -> Tuple[datetime, datetime, str]:
    """단일 시점/기간 토큰을 (start_kst, end_exclusive_kst, label)으로 파싱."""
    text = _strip_trailing_scope(token.strip())
    if not text:
        raise PeriodParseError("기간 값이 비어 있습니다.")

    # 1. 연도 + 상반기/하반기 (예: 2024 상반기, 2024년 하반기)
    m = re.fullmatch(r"(\d{4})\s*년?\s*(상반기|하반기)", text)
    if m:
        year = int(m.group(1))
        half = m.group(2)
        if half == "상반기":
            return (
                datetime(year, 1, 1, tzinfo=KST),
                datetime(year, 7, 1, tzinfo=KST),
                f"{year}년 상반기",
            )
        return (
            datetime(year, 7, 1, tzinfo=KST),
            datetime(year + 1, 1, 1, tzinfo=KST),
            f"{year}년 하반기",
        )

    # 1-2. 연도 + 초/중반/말 (예: 2020초, 2023년 말)
    m = re.fullmatch(r"(\d{4})\s*년?\s*(초|초반|중반|말|후반)", text)
    if m:
        year = int(m.group(1))
        part = m.group(2)
        if part in {"초", "초반"}:
            return datetime(year, 1, 1, tzinfo=KST), datetime(year, 5, 1, tzinfo=KST), f"{year}년 초"
        if part == "중반":
            return datetime(year, 5, 1, tzinfo=KST), datetime(year, 9, 1, tzinfo=KST), f"{year}년 중반"
        return datetime(year, 9, 1, tzinfo=KST), datetime(year + 1, 1, 1, tzinfo=KST), f"{year}년 말"

    # 2. 연도 + 분기 (예: 2024 1분기, 2024년 3분기, 2024Q2, 2024-Q4)
    m = re.fullmatch(r"(\d{4})\s*(?:년\s*([1-4])\s*분기|[- ]?[Qq]([1-4])|\s+([1-4])\s*분기)", text)
    if m:
        year = int(m.group(1))
        quarter = int(m.group(2) or m.group(3) or m.group(4))
        start_month = (quarter - 1) * 3 + 1
        end_month = start_month + 2
        return (
            datetime(year, start_month, 1, tzinfo=KST),
            _month_end_exclusive(year, end_month),
            f"{year}년 {quarter}분기",
        )

    # 3. 연-월-일 (예: 2024-03-15, 2024.3.5, 2024/03/15, 2024년 3월 15일)
    m = re.fullmatch(
        r"(\d{4})\s*(?:[-./]|년\s*)\s*(\d{1,2})\s*(?:[-./]|월\s*)\s*(\d{1,2})\s*일?",
        text,
    )
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            start = datetime(year, month, day, tzinfo=KST)
        except ValueError as exc:
            raise PeriodParseError(f"올바르지 않은 날짜입니다: `{text}`") from exc
        end = start + timedelta(days=1)
        return start, end, f"{year:04d}-{month:02d}-{day:02d}"

    # 4. 연-월 (예: 2024-03, 2024.3, 2024/03, 2024년 3월)
    m = re.fullmatch(r"(\d{4})\s*(?:[-./]|년\s*)\s*(\d{1,2})\s*월?", text)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if not 1 <= month <= 12:
            raise PeriodParseError(f"월은 1~12 사이여야 합니다: `{text}`")
        start = datetime(year, month, 1, tzinfo=KST)
        end = _month_end_exclusive(year, month)
        return start, end, f"{year:04d}-{month:02d}"

    # 5. 연도 (예: 2024, 2024년)
    m = re.fullmatch(r"(\d{4})\s*년?", text)
    if m:
        year = int(m.group(1))
        if not 2015 <= year <= 2100:
            raise PeriodParseError(f"지원하지 않는 연도입니다(2015~2100): `{text}`")
        return (
            datetime(year, 1, 1, tzinfo=KST),
            datetime(year + 1, 1, 1, tzinfo=KST),
            f"{year}년",
        )

    raise PeriodParseError(
        f"활동시기 형식을 이해할 수 없습니다: `{text}`\n"
        "예시: `2024`, `2024-03`, `2024-01 ~ 2024-06`, `2024 상반기`, `최근 3개월`, `전체`"
    )


def parse_activity_period(raw_input: str, now_kst: Optional[datetime] = None) -> ActivityPeriod:
    """사용자 입력 활동시기 문자열을 `ActivityPeriod`로 변환한다.

    지원 예시:
    - 전체 / all / 전체기간
    - 최근 30일 / 최근 2주 / 최근 3개월 / 최근 1년
    - 2024 / 2024년 / 2024 상반기 / 2024 2분기
    - 2024-03 / 2024년 3월 / 2024-03-15
    - 2024-01 ~ 2024-06 / 2024-01-01 ~ 2024-03-31 / 2024-06 ~ 현재
    """
    cleaned = raw_input.strip()
    if not cleaned:
        raise PeriodParseError("활동시기를 입력해 주세요. (예: `2024-03`, `2024-01 ~ 2024-06`, `최근 3개월`, `전체`)")

    now = now_kst.astimezone(KST) if now_kst else datetime.now(KST)

    # 전체 기간
    if cleaned.lower() in {"전체", "전체기간", "전체 기간", "all", "전부", "모두"}:
        return ActivityPeriod(
            raw_input=raw_input,
            label="전체 기간",
            start_utc=None,
            end_utc=None,
            cache_key="ALL",
            is_open_ended=True,
        )

    # '2020~2023전체', '2023년 전체', '2020~2023년까지' 등 끝의 수식어 정리
    cleaned = _strip_trailing_scope(cleaned)

    # 최근 N일 / N주 / N개월 / N달 / N년
    m = re.fullmatch(r"최근\s*(\d+)\s*(일|주|주일|개월|달|년)", cleaned)
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        if amount <= 0:
            raise PeriodParseError("최근 기간 숫자는 1 이상이어야 합니다.")

        if unit == "일":
            start_kst = now - timedelta(days=amount)
            label = f"최근 {amount}일"
            unit_key = "D"
        elif unit in {"주", "주일"}:
            start_kst = now - timedelta(weeks=amount)
            label = f"최근 {amount}주"
            unit_key = "W"
        elif unit in {"개월", "달"}:
            start_kst = _subtract_months(now, amount)
            label = f"최근 {amount}개월"
            unit_key = "M"
        else:
            start_kst = _subtract_months(now, amount * 12)
            label = f"최근 {amount}년"
            unit_key = "Y"

        return ActivityPeriod(
            raw_input=raw_input,
            label=label,
            start_utc=start_kst.astimezone(timezone.utc),
            end_utc=now.astimezone(timezone.utc),
            cache_key=f"RECENT:{amount}{unit_key}",
            is_open_ended=True,
        )

    # 범위 구분자 (~, 공백 포함 -, 두 4자리 연도 사이 -, "부터/에서 ... 까지")
    range_parts: Optional[Tuple[str, str]] = None
    if "~" in cleaned:
        left, right = cleaned.split("~", 1)
        range_parts = (left.strip(), right.strip())
    elif " - " in cleaned:
        left, right = cleaned.split(" - ", 1)
        range_parts = (left.strip(), right.strip())
    else:
        m_years = re.fullmatch(r"(\d{4}\s*년?)\s*-\s*(\d{4}\s*년?)", cleaned)
        if m_years:
            range_parts = (m_years.group(1).strip(), m_years.group(2).strip())
        else:
            m_kor = re.fullmatch(r"(.+?)\s*(?:부터|에서)\s*(.+?)(?:\s*까지)?", cleaned)
            if m_kor:
                range_parts = (m_kor.group(1).strip(), m_kor.group(2).strip())

    if range_parts is not None:
        left_raw, right_raw = range_parts
        open_end_words = {"", "현재", "지금", "오늘", "now"}

        if not left_raw and right_raw.lower() in open_end_words:
            return ActivityPeriod(
                raw_input=raw_input,
                label="전체 기간",
                start_utc=None,
                end_utc=None,
                cache_key="ALL",
                is_open_ended=True,
            )

        if left_raw:
            start_kst, _, left_label = _parse_single_token(left_raw)
        else:
            start_kst = None
            left_label = "처음"

        is_open_end = right_raw.lower() in open_end_words
        if is_open_end:
            end_kst = now
            right_label = "현재"
        else:
            _, end_kst, right_label = _parse_single_token(right_raw)

        if start_kst is not None and end_kst is not None and start_kst >= end_kst:
            raise PeriodParseError(
                f"시작 시기가 종료 시기보다 늦습니다: `{left_label} ~ {right_label}`"
            )

        start_utc = start_kst.astimezone(timezone.utc) if start_kst else None
        end_utc = end_kst.astimezone(timezone.utc) if end_kst else None
        if is_open_end:
            start_part = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ") if start_utc else "START"
            cache_key = f"OPEN:{start_part}..NOW"
        else:
            cache_key = ""

        return ActivityPeriod(
            raw_input=raw_input,
            label=f"{left_label} ~ {right_label}",
            start_utc=start_utc,
            end_utc=end_utc,
            cache_key=cache_key,
            is_open_ended=is_open_end,
        )

    # 단일 기간
    start_kst, end_kst, label = _parse_single_token(cleaned)
    return ActivityPeriod(
        raw_input=raw_input,
        label=label,
        start_utc=start_kst.astimezone(timezone.utc),
        end_utc=end_kst.astimezone(timezone.utc),
    )
