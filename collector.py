"""디스코드 서버 채널에서 대상 구성원의 활동시기 메시지를 실시간 수집하는 모듈."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Awaitable, Callable, List, Optional

import discord

from period_parser import ActivityPeriod, KST

logger = logging.getLogger(__name__)

URL_ONLY_RE = re.compile(r"^(?:https?://\S+\s*)+$")
CUSTOM_EMOJI_RE = re.compile(r"<a?:([a-zA-Z0-9_]+):\d+>")
CHANNEL_MENTION_RE = re.compile(r"<#(\d+)>")
ROLE_MENTION_RE = re.compile(r"<@&(\d+)>")
USER_MENTION_RE = re.compile(r"<@!?(\d+)>")
WHITESPACE_RE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class CollectedMessage:
    """수집 및 정제된 단일 메시지."""

    content: str
    created_at: datetime
    channel_name: str


@dataclass(frozen=True)
class CollectionResult:
    """메시지 수집 결과 요약."""

    messages: List[CollectedMessage]
    scanned_channels: int
    skipped_channels: int
    total_messages_scanned: int


ProgressCallback = Callable[[str], Awaitable[None]]


def clean_message_content(message: discord.Message) -> Optional[str]:
    """말투 특징은 유지하면서 ID·순수 링크 등 불필요한 노이즈만 정리한다."""
    text = (message.content or "").strip()
    if not text:
        return None

    # 순수 URL만 있는 메시지(링크 공유 등)는 말투 분석에 도움이 되지 않으므로 제외
    if URL_ONLY_RE.fullmatch(text):
        return None

    # 커스텀 이모지를 <:name:id> -> :name: 형태로 가독화
    text = CUSTOM_EMOJI_RE.sub(r":\1:", text)

    # 멘션을 실제 표시 이름으로 치환
    mention_map = {str(u.id): u.display_name for u in message.mentions}
    text = USER_MENTION_RE.sub(lambda m: f"@{mention_map.get(m.group(1), '멤버')}", text)

    role_map = {str(r.id): r.name for r in message.role_mentions}
    text = ROLE_MENTION_RE.sub(lambda m: f"@{role_map.get(m.group(1), '역할')}", text)

    channel_map = {str(c.id): c.name for c in message.channel_mentions}
    text = CHANNEL_MENTION_RE.sub(lambda m: f"#{channel_map.get(m.group(1), '채널')}", text)

    # 줄바꿈은 말투 습관이므로 보존하고, 연속 공백만 살짝 정리
    lines = [WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)

    if not text:
        return None

    # 지나치게 긴 복붙/공지성 장문은 말투 왜곡 방지를 위해 앞부분만 사용
    if len(text) > 300:
        text = text[:300] + "..."

    return text


def _order_channels(
    channels: List[discord.TextChannel],
    current_channel_id: Optional[int],
) -> List[discord.TextChannel]:
    """현재 명령어를 실행한 채널을 우선 탐색하고, 나머지는 최근 활동 순으로 정렬."""
    def sort_key(ch: discord.TextChannel):
        is_current = 0 if ch.id == current_channel_id else 1
        last_id = ch.last_message_id or 0
        return (is_current, -last_id)

    return sorted(channels, key=sort_key)


def _sample_evenly(messages: List[CollectedMessage], max_count: int) -> List[CollectedMessage]:
    """수집된 메시지를 시간순으로 정렬한 뒤 고르게 샘플링한다."""
    ordered = sorted(messages, key=lambda item: item.created_at)
    if len(ordered) <= max_count:
        return ordered

    step = (len(ordered) - 1) / (max_count - 1)
    indices = [round(i * step) for i in range(max_count)]
    seen = set()
    sampled: List[CollectedMessage] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            sampled.append(ordered[idx])
    return sampled


async def collect_member_messages(
    guild: discord.Guild,
    member: discord.Member,
    period: ActivityPeriod,
    *,
    target_channel: Optional[discord.TextChannel] = None,
    current_channel_id: Optional[int] = None,
    max_collected: int = 180,
    max_scan_per_channel: int = 2000,
    progress_callback: Optional[ProgressCallback] = None,
) -> CollectionResult:
    """지정한 구성원의 활동시기 메시지를 서버 채널에서 실시간 수집한다."""
    me = guild.me
    if me is None:
        raise RuntimeError("서버 내 봇 멤버 정보를 확인할 수 없습니다.")

    if target_channel is not None:
        candidate_channels = [target_channel]
    else:
        candidate_channels = _order_channels(list(guild.text_channels), current_channel_id)

    readable_channels: List[discord.TextChannel] = []
    skipped_channels = 0
    for ch in candidate_channels:
        perms = ch.permissions_for(me)
        if perms.view_channel and perms.read_message_history:
            readable_channels.append(ch)
        else:
            skipped_channels += 1

    if not readable_channels:
        return CollectionResult(
            messages=[],
            scanned_channels=0,
            skipped_channels=skipped_channels,
            total_messages_scanned=0,
        )

    # 여러 채널을 탐색할 때 한 채널만 쏠리지 않도록 채널당 소프트 상한 계산
    per_channel_target = max_collected
    if len(readable_channels) > 1:
        per_channel_target = max(35, min(max_collected, (max_collected * 2) // len(readable_channels) + 20))

    collected: List[CollectedMessage] = []
    scanned_channels = 0
    total_scanned = 0

    for idx, channel in enumerate(readable_channels, start=1):
        if len(collected) >= max_collected:
            break

        if progress_callback and (idx == 1 or idx % 3 == 0 or idx == len(readable_channels)):
            await progress_callback(
                f"🔍 **{member.display_name}**님의 `{period.label}` 말투 데이터를 수집 중... "
                f"({idx}/{len(readable_channels)} 채널 탐색, 현재 {len(collected)}개 발견)"
            )

        channel_found = 0
        last_text: Optional[str] = None
        scanned_channels += 1

        try:
            async for msg in channel.history(
                limit=max_scan_per_channel,
                after=period.after_utc,
                before=period.before_utc,
                oldest_first=False,
            ):
                total_scanned += 1
                if msg.author.id != member.id:
                    continue

                cleaned = clean_message_content(msg)
                if not cleaned:
                    continue

                # 같은 문구 도배 연속 중복 제거
                if cleaned == last_text:
                    continue
                last_text = cleaned

                collected.append(
                    CollectedMessage(
                        content=cleaned,
                        created_at=msg.created_at.astimezone(KST),
                        channel_name=channel.name,
                    )
                )
                channel_found += 1

                if len(collected) >= max_collected or channel_found >= per_channel_target:
                    break
        except discord.Forbidden:
            skipped_channels += 1
            logger.warning("채널 #%s 읽기 권한 부족으로 건너뜀", channel.name)
        except discord.HTTPException as exc:
            logger.warning("채널 #%s 기록 조회 중 HTTP 오류: %s", channel.name, exc)

    final_messages = _sample_evenly(collected, max_collected)
    return CollectionResult(
        messages=final_messages,
        scanned_channels=scanned_channels,
        skipped_channels=skipped_channels,
        total_messages_scanned=total_scanned,
    )
