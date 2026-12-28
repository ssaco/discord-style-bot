"""채널별 활성 말투 대화 세션을 관리하는 모듈."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional

from style_engine import ChatTurn, StyleProfile


@dataclass
class ChannelSession:
    """단일 채널에서 진행 중인 말투 대화 세션."""

    channel_id: int
    guild_id: int
    target_member_id: int
    target_member_name: str
    started_by_name: str
    profile: StyleProfile
    max_history: int = 24
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    reply_count: int = 0
    history: Deque[ChatTurn] = field(default_factory=deque)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def add_exchange(self, speaker_name: str, user_text: str, bot_reply: str) -> None:
        """유저 발화와 봇 응답 쌍을 대화 히스토리에 기록한다."""
        self.history.append(ChatTurn(role="user", text=f"[{speaker_name}]: {user_text}"))
        self.history.append(ChatTurn(role="model", text=bot_reply))
        self.reply_count += 1

        while len(self.history) > self.max_history:
            self.history.popleft()

    def get_history_snapshot(self) -> List[ChatTurn]:
        return list(self.history)


class SessionManager:
    """채널 ID 기준으로 활성 세션을 생성·조회·종료한다."""

    def __init__(self, max_history: int = 24) -> None:
        self._sessions: Dict[int, ChannelSession] = {}
        self._starting_channels: set[int] = set()
        self._max_history = max_history

    def is_starting(self, channel_id: int) -> bool:
        return channel_id in self._starting_channels

    def mark_starting(self, channel_id: int) -> None:
        self._starting_channels.add(channel_id)

    def unmark_starting(self, channel_id: int) -> None:
        self._starting_channels.discard(channel_id)

    def start(
        self,
        *,
        channel_id: int,
        guild_id: int,
        target_member_id: int,
        target_member_name: str,
        started_by_name: str,
        profile: StyleProfile,
    ) -> ChannelSession:
        session = ChannelSession(
            channel_id=channel_id,
            guild_id=guild_id,
            target_member_id=target_member_id,
            target_member_name=target_member_name,
            started_by_name=started_by_name,
            profile=profile,
            max_history=self._max_history,
        )
        self._sessions[channel_id] = session
        return session

    def get(self, channel_id: int) -> Optional[ChannelSession]:
        return self._sessions.get(channel_id)

    def stop(self, channel_id: int) -> Optional[ChannelSession]:
        return self._sessions.pop(channel_id, None)
