"""디스코드 서버 구성원 활동시기 말투 학습 & 대화 봇 메인 모듈."""

from __future__ import annotations

import logging
import time
from datetime import timedelta, timezone
from typing import List, Optional, Sequence, Tuple, Union

import discord
from discord import app_commands

from cache_store import StyleCacheStore
from collector import (
    CollectedMessage,
    clean_message_content,
    collect_gallery_images,
    collect_member_messages,
    is_gallery_channel_name,
    resolve_image_mime,
)
from config import BotConfig, load_config
from period_parser import ActivityPeriod, KST, PeriodParseError, parse_activity_period
from session_manager import SessionManager
from style_engine import GeminiStyleEngine, StyleEngineError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("style-bot")

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10MB
_resolve_image_mime = resolve_image_mime


class StylePersonaBot(discord.Client):
    """구성원별·시기별 말투를 분석(텍스트+캡처 이미지)하고 캐싱해 대화하는 디스코드 봇."""

    def __init__(self, config: BotConfig) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True

        super().__init__(intents=intents)
        self.config = config
        self.tree = app_commands.CommandTree(self)
        self.engine = GeminiStyleEngine(
            api_key=config.gemini_api_key,
            model=config.gemini_model,
            max_analysis_messages=config.max_analysis_messages,
            max_few_shot_examples=config.max_few_shot_examples,
        )
        self.cache = StyleCacheStore(db_path=config.cache_db_path)
        self.sessions = SessionManager(max_history=config.max_chat_history)

        self._register_commands()

    async def setup_hook(self) -> None:
        if self.config.guild_id:
            guild = discord.Object(id=self.config.guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)
            logger.info("길드(%s)에 슬래시 명령어 %d개 즉시 동기화 완료", self.config.guild_id, len(synced))
        else:
            synced = await self.tree.sync()
            logger.info("전역 슬래시 명령어 %d개 동기화 완료 (반영까지 최대 몇 분 소요 가능)", len(synced))

    async def on_ready(self) -> None:
        logger.info(
            "봇 로그인 완료: %s (ID: %s) | 모델: %s | 캐시DB: %s",
            self.user,
            self.user.id if self.user else "-",
            self.engine.model,
            self.config.cache_db_path,
        )
        await self.change_presence(
            activity=discord.Activity(
                type=discord.ActivityType.listening,
                name="/시작 · /갤러리학습 · /인기목록",
            )
        )

    async def _ingest_screenshot_attachments(
        self,
        *,
        guild_id: int,
        member: discord.Member,
        period: ActivityPeriod,
        attachments: Sequence[discord.Attachment],
        speaker_alias: Optional[str],
        uploaded_by: str,
    ) -> Tuple[int, int, List[str], List[str]]:
        """첨부된 채팅 캡처 이미지들에서 대상 구성원 발화를 추출해 저장한다.

        Returns:
            (새로 저장된 발화 수, 추출된 총 발화 수, 미리보기 샘플, 참고 메모 목록)
        """
        target_names: List[str] = []
        for candidate in (speaker_alias, member.display_name, member.global_name, member.name):
            if candidate and candidate.strip():
                target_names.append(candidate.strip())

        server_lore = self.cache.get_lore_texts(
            guild_id=guild_id,
            target_member_id=member.id,
            extra_file_path=self.config.lore_file_path,
        )

        total_saved = 0
        total_extracted = 0
        preview_samples: List[str] = []
        notes: List[str] = []

        for attachment in attachments:
            mime_type = _resolve_image_mime(attachment)
            if mime_type is None:
                raise StyleEngineError(
                    f"`{attachment.filename}`은 지원하지 않는 이미지 형식입니다. (PNG, JPG, WEBP, GIF만 지원)"
                )
            if attachment.size > MAX_IMAGE_BYTES:
                raise StyleEngineError(
                    f"`{attachment.filename}` 파일 크기가 10MB를 초과합니다."
                )

            image_bytes = await attachment.read()
            result = await self.engine.extract_messages_from_screenshot(
                image_bytes=image_bytes,
                mime_type=mime_type,
                target_names=target_names,
                server_lore=server_lore,
                strict_speaker_match=False,
            )

            total_extracted += len(result.messages)
            if result.messages:
                saved = self.cache.save_capture_messages(
                    guild_id=guild_id,
                    member_id=member.id,
                    period=period,
                    utterances=result.messages,
                    source_filename=attachment.filename,
                    uploaded_by=uploaded_by,
                )
                total_saved += saved
                for msg in result.messages:
                    if len(preview_samples) < 5:
                        preview_samples.append(msg)
            if result.notes:
                notes.append(f"`{attachment.filename}`: {result.notes}")

        return total_saved, total_extracted, preview_samples, notes

    async def _scan_gallery_channels_for_member(
        self,
        *,
        guild: discord.Guild,
        member: discord.Member,
        period: ActivityPeriod,
        target_channel: Optional[Union[discord.TextChannel, discord.ForumChannel]] = None,
        speaker_alias: Optional[str] = None,
        max_images: int = 15,
        progress_callback=None,
    ) -> Tuple[List[str], int, int, int, int, List[str]]:
        """박제·상태메시지 갤러리 채널의 미스캔 캡처 이미지를 자동 분석해 저장한다.

        Returns:
            (탐색 채널명 목록, 새로 스캔한 이미지 수, 이미 스캔 건너뛴 이미지 수,
             새로 저장된 발화 수, 추출 총 발화 수, 미리보기 샘플)
        """
        already_scanned = self.cache.get_scanned_attachment_ids(guild.id, member.id)
        gallery = await collect_gallery_images(
            guild,
            period,
            keywords=self.config.gallery_channel_keywords,
            target_channel=target_channel,
            skip_attachment_ids=already_scanned,
            max_images=max_images,
        )

        if not gallery.images:
            return (
                gallery.matched_channel_names,
                0,
                gallery.skipped_already_scanned,
                0,
                0,
                [],
            )

        target_names: List[str] = []
        for candidate in (speaker_alias, member.display_name, member.global_name, member.name):
            if candidate and candidate.strip():
                target_names.append(candidate.strip())

        server_lore = self.cache.get_lore_texts(
            guild_id=guild.id,
            target_member_id=member.id,
            extra_file_path=self.config.lore_file_path,
        )

        scanned_now = 0
        total_saved = 0
        total_extracted = 0
        previews: List[str] = []
        last_notify = 0.0
        channels_preview = ", ".join(f"`#{name}`" for name in gallery.matched_channel_names[:4])

        for idx, item in enumerate(gallery.images, start=1):
            now_ts = time.monotonic()
            if progress_callback and (idx == 1 or idx == len(gallery.images) or (now_ts - last_notify) >= 2.5):
                last_notify = now_ts
                await progress_callback(
                    f"🖼️ {channels_preview} 캡처본에서 **{member.display_name}**님 발화 자동 학습 중... "
                    f"({idx}/{len(gallery.images)}장 분석, 현재 {total_extracted}개 추출)"
                )

            try:
                image_bytes = await item.attachment.read()
                result = await self.engine.extract_messages_from_screenshot(
                    image_bytes=image_bytes,
                    mime_type=item.mime_type,
                    target_names=target_names,
                    server_lore=server_lore,
                    context_hint=item.context_hint,
                    strict_speaker_match=True,
                )
            except Exception as exc:
                logger.warning(
                    "갤러리 이미지(%s / %s) 분석 건너뜀: %s",
                    item.channel_name,
                    item.attachment.filename,
                    exc,
                )
                continue

            scanned_now += 1
            extracted_cnt = len(result.messages)
            total_extracted += extracted_cnt

            if result.messages:
                # 게시 날짜(KST) 기준 하루 범위로 저장해 연도/월/전체 기간 요청 시 자동 포함되도록 처리
                kst_dt = item.created_at_utc.astimezone(KST)
                day_start_kst = kst_dt.replace(hour=0, minute=0, second=0, microsecond=0)
                day_end_kst = day_start_kst + timedelta(days=1)
                date_label = day_start_kst.strftime("%Y-%m-%d")
                item_period = ActivityPeriod(
                    raw_input=date_label,
                    label=f"갤러리:{item.channel_name}({date_label})",
                    start_utc=day_start_kst.astimezone(timezone.utc),
                    end_utc=day_end_kst.astimezone(timezone.utc),
                )
                saved = self.cache.save_capture_messages(
                    guild_id=guild.id,
                    member_id=member.id,
                    period=item_period,
                    utterances=result.messages,
                    source_filename=f"{item.channel_name}/{item.attachment.filename}",
                    uploaded_by="자동갤러리학습",
                )
                total_saved += saved
                for msg in result.messages:
                    if len(previews) < 5:
                        previews.append(msg)

            self.cache.mark_gallery_image_scanned(
                guild_id=guild.id,
                member_id=member.id,
                attachment_id=item.attachment.id,
                channel_name=item.channel_name,
                extracted_count=extracted_cnt,
            )

        return (
            gallery.matched_channel_names,
            scanned_now,
            gallery.skipped_already_scanned,
            total_saved,
            total_extracted,
            previews,
        )

    def _build_start_embed(
        self,
        *,
        member: discord.Member,
        period_label: str,
        summary: str,
        speech_level: str,
        tone_and_vibe: str,
        frequent_expressions: Sequence[str],
        discord_msg_count: int,
        capture_msg_count: int,
        scanned_channels: int,
        from_cache: bool,
        hit_count: int,
        replaced_prev: bool,
    ) -> discord.Embed:
        embed = discord.Embed(
            title=f"💬 {member.display_name} ({period_label}) 말투 대화 시작!",
            description=summary,
            color=discord.Color.gold() if from_cache else discord.Color.blurple(),
        )
        embed.set_thumbnail(url=member.display_avatar.url)

        total_samples = discord_msg_count + capture_msg_count
        source_parts = []
        if discord_msg_count > 0:
            source_parts.append(f"디스코드 채팅 **{discord_msg_count}개** ({scanned_channels}개 채널)")
        if capture_msg_count > 0:
            source_parts.append(f"박제·갤러리/캡처 **{capture_msg_count}개**")
        source_desc = " + ".join(source_parts) if source_parts else f"총 **{total_samples}개**"

        cache_badge = (
            f"⚡ 통합 캐시에서 즉시 불러옴 (누적 요청 **{hit_count}회**)"
            if from_cache
            else f"💾 채팅+갤러리 통합 분석 및 캐시 저장 완료 (누적 요청 **{hit_count}회**)"
        )
        embed.add_field(
            name="📊 통합 학습 데이터",
            value=f"{source_desc}\n{cache_badge}",
            inline=False,
        )
        embed.add_field(name="🗣️ 말높임 / 호칭", value=speech_level[:256], inline=True)
        embed.add_field(name="✨ 분위기 / 텐션", value=tone_and_vibe[:256], inline=True)

        if frequent_expressions:
            expr_preview = ", ".join(f"`{e}`" for e in frequent_expressions[:8])
            embed.add_field(name="🏷️ 자주 쓰는 표현", value=expr_preview[:1024], inline=False)

        footer_parts = ["이제 이 채널에서 말을 걸면 해당 말투로 대답해요! 종료하려면 /중단 을 입력하세요."]
        if total_samples < 10:
            footer_parts.insert(0, "⚠️ 학습된 메시지가 적어 정확도가 낮을 수 있어요(/캡처학습 으로 보강 가능).")
        if replaced_prev:
            footer_parts.insert(0, "ℹ️ 기존에 진행 중이던 대화를 새 말투로 전환했습니다.")
        embed.set_footer(text=" ".join(footer_parts))
        return embed

    def _register_commands(self) -> None:
        @self.tree.command(
            name="시작",
            description="서버 구성원의 특정 활동시기 말투를 분석(또는 캐시 로드)해 대화를 시작합니다.",
        )
        @app_commands.guild_only()
        @app_commands.describe(
            구성원="말투를 분석할 서버 구성원을 선택하세요.",
            활동시기="분석할 시기 (예: 2024, 2024-03, 2024-01 ~ 2024-06, 2024 상반기, 최근 3개월, 전체)",
            채널="(선택) 특정 채널의 메시지만 분석하고 싶을 때 지정하세요. 비우면 전체 채널을 탐색합니다.",
            캡처이미지="(선택) 채팅 캡처 이미지를 함께 첨부하면 이미지 속 말투도 같이 학습합니다.",
            화자이름="(선택) 캡처 이미지 속 닉네임이 현재 디스코드 이름과 다를 때 입력하세요.",
            새로분석="(선택) True로 설정하면 저장된 캐시를 무시하고 처음부터 다시 분석합니다.",
        )
        async def start_chat(
            interaction: discord.Interaction,
            구성원: discord.Member,
            활동시기: str,
            채널: Optional[discord.TextChannel] = None,
            캡처이미지: Optional[discord.Attachment] = None,
            화자이름: Optional[str] = None,
            새로분석: bool = False,
        ) -> None:
            if interaction.guild is None or interaction.channel is None:
                await interaction.response.send_message(
                    "이 명령어는 서버 텍스트 채널에서만 사용할 수 있어요.",
                    ephemeral=True,
                )
                return

            if 구성원.bot:
                await interaction.response.send_message(
                    "다른 봇의 말투는 분석할 수 없어요. 서버 구성원(사람)을 선택해 주세요!",
                    ephemeral=True,
                )
                return

            try:
                period = parse_activity_period(활동시기)
            except PeriodParseError as exc:
                await interaction.response.send_message(f"❌ {exc}", ephemeral=True)
                return

            channel_id = interaction.channel.id
            channel_scope_id = 채널.id if 채널 else 0

            if self.sessions.is_starting(channel_id):
                await interaction.response.send_message(
                    "⏳ 이미 이 채널에서 말투를 분석하고 있어요. 잠시만 기다려 주세요!",
                    ephemeral=True,
                )
                return

            self.sessions.mark_starting(channel_id)
            await interaction.response.defer(thinking=True)

            try:
                async def update_status(text: str) -> None:
                    try:
                        await interaction.edit_original_response(content=text)
                    except discord.HTTPException:
                        pass

                # 1. 캐시 조회 (새 캡처 첨부가 없고 새로분석=False일 때)
                should_scan_gallery = self.config.max_gallery_images_per_start > 0 and (
                    채널 is None or is_gallery_channel_name(채널.name, self.config.gallery_channel_keywords)
                )
                gallery_already_scanned_this_run = False

                if 캡처이미지 is None and not 새로분석:
                    cached = self.cache.get_cached_profile(
                        guild_id=interaction.guild.id,
                        member_id=구성원.id,
                        period=period,
                        channel_scope_id=channel_scope_id,
                        open_ttl_hours=self.config.open_period_cache_ttl_hours,
                    )
                    if cached is not None:
                        needs_remerge = False

                        # 같은 기간에 새로 추가된 갤러리/캡처 데이터가 아직 캐시에 통합되지 않았는지 확인
                        existing_captures = self.cache.get_capture_messages(
                            guild_id=interaction.guild.id,
                            member_id=구성원.id,
                            period=period,
                        )
                        if len(existing_captures) > cached.capture_message_count:
                            needs_remerge = True
                        elif should_scan_gallery:
                            # 같은 기간의 박제·갤러리 채널에 아직 스캔하지 않은 새 이미지가 있으면 자동 통합
                            _, _, _, new_gallery_saved, _, _ = await self._scan_gallery_channels_for_member(
                                guild=interaction.guild,
                                member=구성원,
                                period=period,
                                target_channel=채널,
                                speaker_alias=화자이름,
                                max_images=self.config.max_gallery_images_per_start,
                                progress_callback=update_status,
                            )
                            gallery_already_scanned_this_run = True
                            if new_gallery_saved > 0:
                                needs_remerge = True

                        if not needs_remerge:
                            replaced_prev = self.sessions.get(channel_id) is not None
                            self.sessions.start(
                                channel_id=channel_id,
                                guild_id=interaction.guild.id,
                                target_member_id=구성원.id,
                                target_member_name=구성원.display_name,
                                started_by_name=interaction.user.display_name,
                                profile=cached.profile,
                            )
                            embed = self._build_start_embed(
                                member=구성원,
                                period_label=cached.period_label,
                                summary=cached.profile.summary,
                                speech_level=cached.profile.speech_level,
                                tone_and_vibe=cached.profile.tone_and_vibe,
                                frequent_expressions=cached.profile.frequent_expressions,
                                discord_msg_count=cached.discord_message_count,
                                capture_msg_count=cached.capture_message_count,
                                scanned_channels=cached.scanned_channels,
                                from_cache=True,
                                hit_count=cached.hit_count,
                                replaced_prev=replaced_prev,
                            )
                            await interaction.edit_original_response(content=None, embed=embed)
                            return

                # 2. 선택적 첨부 캡처 이미지 학습
                if 캡처이미지 is not None:
                    await update_status(
                        f"🖼️ 첨부한 채팅 캡처 이미지에서 **{구성원.display_name}**님의 발화를 읽고 있어요..."
                    )
                    await self._ingest_screenshot_attachments(
                        guild_id=interaction.guild.id,
                        member=구성원,
                        period=period,
                        attachments=[캡처이미지],
                        speaker_alias=화자이름,
                        uploaded_by=interaction.user.display_name,
                    )

                # 3. 디스코드 채널 기록 실시간 수집
                await update_status(
                    f"🔍 **{구성원.display_name}**님의 `{period.label}` 메시지를 불러오고 있어요..."
                )
                collection = await collect_member_messages(
                    interaction.guild,
                    구성원,
                    period,
                    target_channel=채널,
                    current_channel_id=channel_id,
                    max_collected=self.config.max_collected_messages,
                    max_scan_per_channel=self.config.max_scan_per_channel,
                    progress_callback=update_status,
                )

                # 3-2. 박제·상태메시지 갤러리 채널의 미스캔 캡처 이미지 자동 학습
                if should_scan_gallery and not gallery_already_scanned_this_run:
                    await self._scan_gallery_channels_for_member(
                        guild=interaction.guild,
                        member=구성원,
                        period=period,
                        target_channel=채널,
                        speaker_alias=화자이름,
                        max_images=self.config.max_gallery_images_per_start,
                        progress_callback=update_status,
                    )

                # 4. 저장된 캡처 이미지(수동 + 박제/갤러리 자동 학습) 발화 병합
                capture_messages = self.cache.get_capture_messages(
                    guild_id=interaction.guild.id,
                    member_id=구성원.id,
                    period=period,
                )

                combined_messages: List[CollectedMessage] = sorted(
                    list(collection.messages) + list(capture_messages),
                    key=lambda m: m.created_at,
                )

                if not combined_messages:
                    scope_desc = f"`#{채널.name}` 채널" if 채널 else f"읽기 가능한 {collection.scanned_channels}개 채널"
                    await interaction.edit_original_response(
                        content=(
                            f"😢 **{구성원.display_name}**님의 `{period.label}` 기간 메시지를 찾지 못했어요.\n"
                            f"- 탐색 범위: {scope_desc} (총 {collection.total_messages_scanned:,}개 메시지 확인)\n"
                            "- 활동시기를 더 넓히거나(`전체`, `최근 6개월` 등), `/캡처학습`으로 채팅 캡처 이미지를 먼저 학습시켜 보세요!"
                        )
                    )
                    return

                await update_status(
                    f"🧠 **{구성원.display_name}**님의 `{period.label}` 데이터 "
                    f"(디스코드 {len(collection.messages)}개 + 캡처 {len(capture_messages)}개)를 분석하고 있습니다..."
                )

                profile = await self.engine.analyze_style(
                    member_name=구성원.display_name,
                    period_label=period.label,
                    messages=combined_messages,
                )

                saved_entry = self.cache.save_profile(
                    guild_id=interaction.guild.id,
                    member_id=구성원.id,
                    member_name=구성원.display_name,
                    period=period,
                    profile=profile,
                    channel_scope_id=channel_scope_id,
                    scanned_channels=collection.scanned_channels,
                    discord_message_count=len(collection.messages),
                    capture_message_count=len(capture_messages),
                )

                replaced_prev = self.sessions.get(channel_id) is not None
                self.sessions.start(
                    channel_id=channel_id,
                    guild_id=interaction.guild.id,
                    target_member_id=구성원.id,
                    target_member_name=구성원.display_name,
                    started_by_name=interaction.user.display_name,
                    profile=profile,
                )

                embed = self._build_start_embed(
                    member=구성원,
                    period_label=period.label,
                    summary=profile.summary,
                    speech_level=profile.speech_level,
                    tone_and_vibe=profile.tone_and_vibe,
                    frequent_expressions=profile.frequent_expressions,
                    discord_msg_count=len(collection.messages),
                    capture_msg_count=len(capture_messages),
                    scanned_channels=collection.scanned_channels,
                    from_cache=False,
                    hit_count=saved_entry.hit_count,
                    replaced_prev=replaced_prev,
                )
                await interaction.edit_original_response(content=None, embed=embed)

            except StyleEngineError as exc:
                await interaction.edit_original_response(content=f"❌ {exc}")
            except Exception as exc:
                logger.exception("/시작 처리 중 예기치 못한 오류 발생")
                await interaction.edit_original_response(
                    content=f"❌ 말투 분석을 시작하는 중 오류가 발생했습니다: `{exc}`"
                )
            finally:
                self.sessions.unmark_starting(channel_id)

        @self.tree.command(
            name="캡처학습",
            description="채팅 캡처 이미지(디스코드·카카오톡 등)에서 구성원의 말투를 추출해 학습시킵니다.",
        )
        @app_commands.guild_only()
        @app_commands.describe(
            구성원="캡처 이미지 속 말투를 학습할 서버 구성원을 선택하세요.",
            활동시기="이 캡처 대화가 있었던 시기 (예: 2024-03, 2023년, 2022 상반기, 전체)",
            이미지1="채팅 캡처 이미지 (필수, PNG/JPG/WEBP/GIF)",
            이미지2="(선택) 추가 채팅 캡처 이미지 2",
            이미지3="(선택) 추가 채팅 캡처 이미지 3",
            이미지4="(선택) 추가 채팅 캡처 이미지 4",
            이미지5="(선택) 추가 채팅 캡처 이미지 5",
            화자이름="(선택) 캡처 이미지에 표시된 이름/닉네임이 현재 디스코드 이름과 다를 때 입력",
        )
        async def learn_from_capture(
            interaction: discord.Interaction,
            구성원: discord.Member,
            활동시기: str,
            이미지1: discord.Attachment,
            이미지2: Optional[discord.Attachment] = None,
            이미지3: Optional[discord.Attachment] = None,
            이미지4: Optional[discord.Attachment] = None,
            이미지5: Optional[discord.Attachment] = None,
            화자이름: Optional[str] = None,
        ) -> None:
            if interaction.guild is None:
                await interaction.response.send_message(
                    "이 명령어는 서버 채널에서만 사용할 수 있어요.",
                    ephemeral=True,
                )
                return

            if 구성원.bot:
                await interaction.response.send_message(
                    "봇의 말투는 학습할 수 없어요. 서버 구성원을 선택해 주세요!",
                    ephemeral=True,
                )
                return

            try:
                period = parse_activity_period(활동시기)
            except PeriodParseError as exc:
                await interaction.response.send_message(f"❌ {exc}", ephemeral=True)
                return

            attachments = [img for img in (이미지1, 이미지2, 이미지3, 이미지4, 이미지5) if img is not None]
            await interaction.response.defer(thinking=True)

            try:
                await interaction.edit_original_response(
                    content=(
                        f"🖼️ **{구성원.display_name}**님의 `{period.label}` 채팅 캡처 "
                        f"**{len(attachments)}장**을 분석하고 있어요..."
                    )
                )

                saved_count, extracted_count, previews, notes = await self._ingest_screenshot_attachments(
                    guild_id=interaction.guild.id,
                    member=구성원,
                    period=period,
                    attachments=attachments,
                    speaker_alias=화자이름,
                    uploaded_by=interaction.user.display_name,
                )

                if extracted_count == 0:
                    note_text = ("\n" + "\n".join(notes)) if notes else ""
                    await interaction.edit_original_response(
                        content=(
                            f"😢 이미지에서 **{구성원.display_name}**님의 채팅 발화를 찾지 못했어요.{note_text}\n"
                            "팁: 캡처 이미지에 표시된 이름이 현재 디스코드 닉네임과 다르다면 `화자이름` 옵션을 함께 입력해 보세요!"
                        )
                    )
                    return

                total_member_captures = self.cache.count_capture_messages(
                    interaction.guild.id, 구성원.id
                )

                embed = discord.Embed(
                    title=f"🖼️ {구성원.display_name} ({period.label}) 캡처 학습 완료!",
                    description=(
                        f"이미지 **{len(attachments)}장**에서 발화 **{extracted_count}개**를 읽었고, "
                        f"중복 제외 **{saved_count}개**를 새로 저장했어요.\n"
                        f"(현재 이 구성원의 누적 캡처 학습 발화: **{total_member_captures}개**)"
                    ),
                    color=discord.Color.teal(),
                )
                embed.set_thumbnail(url=구성원.display_avatar.url)

                if previews:
                    preview_text = "\n".join(f"• {p[:120]}" for p in previews)
                    embed.add_field(name="📝 추출된 발화 미리보기", value=preview_text[:1024], inline=False)

                if notes:
                    embed.add_field(name="ℹ️ 분석 메모", value="\n".join(notes)[:1024], inline=False)

                embed.set_footer(
                    text=f"이제 /시작 구성원:@{구성원.display_name} 활동시기:{period.label} 을 실행하면 이 캡처 말투까지 함께 반영돼요!"
                )
                await interaction.edit_original_response(content=None, embed=embed)

            except StyleEngineError as exc:
                await interaction.edit_original_response(content=f"❌ {exc}")
            except Exception as exc:
                logger.exception("/캡처학습 처리 중 예기치 못한 오류 발생")
                await interaction.edit_original_response(
                    content=f"❌ 캡처 학습 중 오류가 발생했습니다: `{exc}`"
                )

        @self.tree.command(
            name="갤러리학습",
            description="박제·상태메시지 갤러리 등 채널의 캡처 이미지들을 자동으로 읽어 말투를 학습합니다.",
        )
        @app_commands.guild_only()
        @app_commands.describe(
            구성원="박제/갤러리 캡처본에서 말투를 학습할 서버 구성원을 선택하세요.",
            활동시기="(선택) 탐색할 기간 (기본값: 전체)",
            채널="(선택) 특정 텍스트/포럼 채널만 지정할 때 선택하세요. 비우면 박제·상태메시지·갤러리 채널을 자동 탐지합니다.",
            화자이름="(선택) 캡처 이미지 속 닉네임/실명이 디스코드 이름과 다를 때 추가 힌트로 입력",
            최대이미지수="(선택) 이번에 새로 분석할 최대 이미지 장수 (기본 30장, 최대 80장)",
        )
        async def learn_from_gallery(
            interaction: discord.Interaction,
            구성원: discord.Member,
            활동시기: str = "전체",
            채널: Optional[Union[discord.TextChannel, discord.ForumChannel]] = None,
            화자이름: Optional[str] = None,
            최대이미지수: Optional[app_commands.Range[int, 1, 80]] = None,
        ) -> None:
            if interaction.guild is None:
                await interaction.response.send_message(
                    "이 명령어는 서버 채널에서만 사용할 수 있어요.",
                    ephemeral=True,
                )
                return

            if 구성원.bot:
                await interaction.response.send_message(
                    "봇의 말투는 학습할 수 없어요. 서버 구성원을 선택해 주세요!",
                    ephemeral=True,
                )
                return

            try:
                period = parse_activity_period(활동시기)
            except PeriodParseError as exc:
                await interaction.response.send_message(f"❌ {exc}", ephemeral=True)
                return

            limit_images = 최대이미지수 or self.config.max_gallery_images_per_command
            await interaction.response.defer(thinking=True)

            try:
                async def update_status(text: str) -> None:
                    try:
                        await interaction.edit_original_response(content=text)
                    except discord.HTTPException:
                        pass

                await update_status(
                    f"🔎 박제·상태메시지 갤러리 채널에서 **{구성원.display_name}**님 관련 캡처본을 찾고 있어요..."
                )

                (
                    matched_channels,
                    scanned_now,
                    skipped_scanned,
                    saved_count,
                    extracted_count,
                    previews,
                ) = await self._scan_gallery_channels_for_member(
                    guild=interaction.guild,
                    member=구성원,
                    period=period,
                    target_channel=채널,
                    speaker_alias=화자이름,
                    max_images=limit_images,
                    progress_callback=update_status,
                )

                if not matched_channels:
                    kw_list = ", ".join(self.config.gallery_channel_keywords[:6])
                    await interaction.edit_original_response(
                        content=(
                            f"😢 자동으로 탐지된 박제/갤러리 채널이 없어요. (탐지 키워드: `{kw_list}` 등)\n"
                            "명령어의 `채널` 옵션에서 캡처본이 올라와 있는 채널을 직접 선택해 실행해 보세요!"
                        )
                    )
                    return

                total_member_captures = self.cache.count_capture_messages(
                    interaction.guild.id, 구성원.id
                )
                channels_str = ", ".join(f"`#{name}`" for name in matched_channels[:8])

                # 같은 시간 범위의 디스코드 채팅 내용 + 갤러리/캡처 발화를 하나로 통합 분석·캐싱
                period_captures = self.cache.get_capture_messages(
                    guild_id=interaction.guild.id,
                    member_id=구성원.id,
                    period=period,
                )
                existing_cache = self.cache.get_cached_profile(
                    guild_id=interaction.guild.id,
                    member_id=구성원.id,
                    period=period,
                    channel_scope_id=0,
                    open_ttl_hours=self.config.open_period_cache_ttl_hours,
                )
                need_unified_analysis = (
                    saved_count > 0
                    or existing_cache is None
                    or len(period_captures) > existing_cache.capture_message_count
                )

                unified_summary = ""
                unified_discord_count = existing_cache.discord_message_count if existing_cache else 0
                unified_capture_count = len(period_captures)
                unified_cached = False

                if need_unified_analysis:
                    await update_status(
                        f"🔗 같은 기간(`{period.label}`)의 디스코드 채팅 기록과 갤러리 캡처를 통합 분석하고 있어요..."
                    )
                    collection = await collect_member_messages(
                        interaction.guild,
                        구성원,
                        period,
                        current_channel_id=interaction.channel.id if interaction.channel else None,
                        max_collected=self.config.max_collected_messages,
                        max_scan_per_channel=self.config.max_scan_per_channel,
                        progress_callback=update_status,
                    )
                    combined = sorted(
                        list(collection.messages) + list(period_captures),
                        key=lambda m: m.created_at,
                    )
                    if combined:
                        await update_status(
                            f"🧠 **{구성원.display_name}**님의 `{period.label}` 통합 데이터 "
                            f"(채팅 {len(collection.messages)}개 + 갤러리/캡처 {len(period_captures)}개) 분석 중..."
                        )
                        profile = await self.engine.analyze_style(
                            member_name=구성원.display_name,
                            period_label=period.label,
                            messages=combined,
                        )
                        self.cache.save_profile(
                            guild_id=interaction.guild.id,
                            member_id=구성원.id,
                            member_name=구성원.display_name,
                            period=period,
                            profile=profile,
                            channel_scope_id=0,
                            scanned_channels=collection.scanned_channels,
                            discord_message_count=len(collection.messages),
                            capture_message_count=len(period_captures),
                        )
                        unified_summary = profile.summary
                        unified_discord_count = len(collection.messages)
                        unified_capture_count = len(period_captures)
                        unified_cached = True
                elif existing_cache is not None:
                    unified_summary = existing_cache.profile.summary
                    unified_cached = True

                embed = discord.Embed(
                    title=f"📸+💬 {구성원.display_name} ({period.label}) 갤러리·채팅 통합 학습 완료!",
                    description=(
                        f"갤러리 대상 채널: {channels_str}\n"
                        f"- 새로 분석한 이미지: **{scanned_now}장** (이미 스캔 건너뜀: {skipped_scanned}장)\n"
                        f"- 이번에 추출된 발화/상메: **{extracted_count}개** (신규 저장 **{saved_count}개**)\n"
                        f"- 누적 캡처 학습 발화: **{total_member_captures}개**"
                    ),
                    color=discord.Color.teal(),
                )
                embed.set_thumbnail(url=구성원.display_avatar.url)

                if unified_cached:
                    embed.add_field(
                        name="🔗 같은 기간 통합 분석 및 캐시 상태",
                        value=(
                            f"디스코드 채팅 **{unified_discord_count}개** + 박제·갤러리/캡처 **{unified_capture_count}개** 통합 저장 완료!\n"
                            f"> {unified_summary[:300]}"
                        ),
                        inline=False,
                    )

                if previews:
                    preview_text = "\n".join(f"• {p[:120]}" for p in previews)
                    embed.add_field(name="📝 이번에 추출된 발화·상메 미리보기", value=preview_text[:1024], inline=False)

                embed.set_footer(
                    text=f"이제 /시작 구성원:@{구성원.display_name} 활동시기:{period.label} 을 입력하면 통합 캐시로 바로 대화가 시작돼요!"
                )
                await interaction.edit_original_response(content=None, embed=embed)

            except StyleEngineError as exc:
                await interaction.edit_original_response(content=f"❌ {exc}")
            except Exception as exc:
                logger.exception("/갤러리학습 처리 중 예기치 못한 오류 발생")
                await interaction.edit_original_response(
                    content=f"❌ 갤러리 자동 학습 중 오류가 발생했습니다: `{exc}`"
                )

        @self.tree.command(
            name="인기목록",
            description="이 서버에서 자주 요청되어 캐싱된 인기 구성원/활동시기 목록을 보여줍니다.",
        )
        @app_commands.guild_only()
        async def popular_cache_list(interaction: discord.Interaction) -> None:
            if interaction.guild is None:
                await interaction.response.send_message(
                    "서버 채널에서만 사용할 수 있는 명령어예요.",
                    ephemeral=True,
                )
                return

            entries = self.cache.get_popular_entries(interaction.guild.id, limit=10)
            if not entries:
                await interaction.response.send_message(
                    "아직 캐싱된 말투 기록이 없어요. `/시작`으로 첫 말투 분석을 실행해 보세요!",
                    ephemeral=True,
                )
                return

            lines: List[str] = []
            for rank, entry in enumerate(entries, start=1):
                scope_tag = "전체채널" if entry.channel_scope_id == 0 else f"<#{entry.channel_scope_id}>"
                capture_tag = f" + 캡처 {entry.capture_message_count}개" if entry.capture_message_count > 0 else ""
                lines.append(
                    f"**{rank}. {entry.member_name}** · `{entry.period_label}` ({scope_tag})\n"
                    f"└ 요청 **{entry.hit_count}회** | 학습 데이터: 채팅 {entry.discord_message_count}개{capture_tag}"
                )

            embed = discord.Embed(
                title="🔥 인기 말투 캐시 목록 (즉시 불러오기 가능)",
                description="\n\n".join(lines),
                color=discord.Color.orange(),
            )
            embed.set_footer(text="위 목록의 구성원/활동시기로 /시작 을 실행하면 대기 없이 바로 대화가 시작돼요!")
            await interaction.response.send_message(embed=embed)

        @self.tree.command(
            name="중단",
            description="현재 채널에서 진행 중인 말투 대화를 중단합니다.",
        )
        @app_commands.guild_only()
        async def stop_chat(interaction: discord.Interaction) -> None:
            if interaction.channel is None:
                await interaction.response.send_message(
                    "서버 채널에서만 사용할 수 있는 명령어예요.",
                    ephemeral=True,
                )
                return

            stopped = self.sessions.stop(interaction.channel.id)
            if stopped is None:
                await interaction.response.send_message(
                    "현재 이 채널에서 진행 중인 말투 대화가 없어요.",
                    ephemeral=True,
                )
                return

            embed = discord.Embed(
                title="🛑 말투 대화가 중단되었어요",
                description=(
                    f"**{stopped.target_member_name}**님의 `{stopped.profile.period_label}` 말투 대화를 종료했습니다.\n"
                    f"총 **{stopped.reply_count}회** 대화를 주고받았어요."
                ),
                color=discord.Color.light_grey(),
            )
            embed.set_footer(text="다시 대화하려면 /시작 명령어를 사용해 주세요.")
            await interaction.response.send_message(embed=embed)

        @self.tree.command(
            name="상태",
            description="현재 채널에서 활성화된 말투 대화 정보를 확인합니다.",
        )
        @app_commands.guild_only()
        async def session_status(interaction: discord.Interaction) -> None:
            if interaction.channel is None:
                await interaction.response.send_message(
                    "서버 채널에서만 사용할 수 있는 명령어예요.",
                    ephemeral=True,
                )
                return

            session = self.sessions.get(interaction.channel.id)
            if session is None:
                await interaction.response.send_message(
                    "현재 이 채널에서 진행 중인 말투 대화가 없어요. `/시작`으로 시작해 보세요!",
                    ephemeral=True,
                )
                return

            embed = discord.Embed(
                title=f"📌 현재 대화 중: {session.target_member_name} ({session.profile.period_label})",
                description=session.profile.summary,
                color=discord.Color.green(),
            )
            embed.add_field(name="분석 메시지 수", value=f"{session.profile.sample_count}개", inline=True)
            embed.add_field(name="주고받은 응답", value=f"{session.reply_count}회", inline=True)
            embed.add_field(name="시작한 사람", value=session.started_by_name, inline=True)
            embed.set_footer(text="대화를 끝내려면 /중단 을 입력하세요.")
            await interaction.response.send_message(embed=embed, ephemeral=True)

        lore_group = app_commands.Group(
            name="배경지식",
            description="서버 구성원 별명·관계·밈 등 봇이 기억할 배경지식을 관리합니다.",
            guild_only=True,
        )

        @lore_group.command(
            name="추가",
            description="봇이 대화 맥락으로 기억할 서버 배경지식/별명/밈을 추가합니다.",
        )
        @app_commands.describe(
            내용="봇이 알고 있어야 할 배경지식 (예: 닉네임과 실명, 밈 키워드 등)",
            구성원="(선택) 특정 구성원과 관련된 메모라면 선택하세요.",
        )
        async def lore_add(
            interaction: discord.Interaction,
            내용: str,
            구성원: Optional[discord.Member] = None,
        ) -> None:
            if interaction.guild is None:
                await interaction.response.send_message("서버 채널에서만 사용할 수 있어요.", ephemeral=True)
                return

            cleaned = 내용.strip()
            if not cleaned:
                await interaction.response.send_message("❌ 내용을 입력해 주세요.", ephemeral=True)
                return

            lore_id = self.cache.add_lore(
                guild_id=interaction.guild.id,
                content=cleaned,
                added_by=interaction.user.display_name,
                target_member_id=구성원.id if 구성원 else None,
                target_label=구성원.display_name if 구성원 else "",
            )
            tag = f" ({구성원.display_name} 관련)" if 구성원 else ""
            await interaction.response.send_message(
                f"🧠 배경지식 **#{lore_id}**{tag}을(를) 저장했어요! 지금 대화에도 바로 반영됩니다.\n> {cleaned}",
                ephemeral=True,
            )

        @lore_group.command(
            name="목록",
            description="이 서버에 등록된 배경지식 목록을 확인합니다.",
        )
        async def lore_list(interaction: discord.Interaction) -> None:
            if interaction.guild is None:
                await interaction.response.send_message("서버 채널에서만 사용할 수 있어요.", ephemeral=True)
                return

            db_entries = self.cache.list_lore(interaction.guild.id)
            file_lines = self.cache.get_lore_texts(
                guild_id=interaction.guild.id,
                extra_file_path=self.config.lore_file_path,
            )

            if not db_entries and not file_lines:
                await interaction.response.send_message(
                    "등록된 배경지식이 없어요. `/배경지식 추가`로 별명이나 밈을 등록해 보세요!",
                    ephemeral=True,
                )
                return

            lines: List[str] = []
            if db_entries:
                for entry in db_entries:
                    tag = f"[{entry.target_label}] " if entry.target_label else ""
                    lines.append(f"**#{entry.id}** {tag}{entry.content}")
            # 비공개 파일(data/lore.txt) 전용 항목 표시
            db_contents = {e.content for e in db_entries}
            file_only = [
                line for line in file_lines
                if not any(line.endswith(c) for c in db_contents)
            ]
            if file_only:
                if lines:
                    lines.append("")
                lines.append("**[서버 비공개 파일(data/lore.txt) 기본 지식]**")
                for idx, item in enumerate(file_only, start=1):
                    lines.append(f"• ({idx}) {item}")

            embed = discord.Embed(
                title="🧠 등록된 서버 배경지식",
                description="\n".join(lines)[:4000],
                color=discord.Color.purple(),
            )
            embed.set_footer(text="삭제는 /배경지식 삭제 번호:<숫자> 로 할 수 있어요.")
            await interaction.response.send_message(embed=embed, ephemeral=True)

        @lore_group.command(
            name="삭제",
            description="등록한 배경지식을 번호로 삭제합니다.",
        )
        @app_commands.describe(번호="/배경지식 목록 에서 확인한 번호(#숫자)")
        async def lore_delete(interaction: discord.Interaction, 번호: int) -> None:
            if interaction.guild is None:
                await interaction.response.send_message("서버 채널에서만 사용할 수 있어요.", ephemeral=True)
                return

            deleted = self.cache.delete_lore(interaction.guild.id, 번호)
            if not deleted:
                await interaction.response.send_message(
                    f"❌ **#{번호}** 배경지식을 찾지 못했어요. `/배경지식 목록`에서 번호를 확인해 주세요.",
                    ephemeral=True,
                )
                return

            await interaction.response.send_message(
                f"🗑️ 배경지식 **#{번호}**을(를) 삭제했어요.",
                ephemeral=True,
            )

        self.tree.add_command(lore_group)

    async def on_message(self, message: discord.Message) -> None:
        # 봇 자신의 메시지, 다른 봇, 웹훅, DM 메시지는 무시
        if message.author.bot or message.webhook_id is not None or message.guild is None:
            return

        session = self.sessions.get(message.channel.id)
        if session is None:
            return

        cleaned_text = clean_message_content(message)
        if not cleaned_text:
            return

        # 답장(Reply) 대상이 있으면 짧은 맥락 추가
        if message.reference and isinstance(message.reference.resolved, discord.Message):
            ref_msg = message.reference.resolved
            ref_preview = (ref_msg.content or "").strip().replace("\n", " ")[:80]
            if ref_preview:
                cleaned_text = f"(이전 메시지 '{ref_preview}'에 답장) {cleaned_text}"

        async with session.lock:
            # 락 대기 중 /중단 이나 새 /시작 으로 세션이 바뀌었으면 응답하지 않음
            if self.sessions.get(message.channel.id) is not session:
                return

            try:
                lore_notes = self.cache.get_lore_texts(
                    guild_id=message.guild.id,
                    target_member_id=session.target_member_id,
                    extra_file_path=self.config.lore_file_path,
                )
                async with message.channel.typing():
                    reply = await self.engine.generate_reply(
                        profile=session.profile,
                        history=session.get_history_snapshot(),
                        speaker_name=message.author.display_name,
                        user_message=cleaned_text,
                        server_lore=lore_notes,
                    )

                # 응답 생성 도중 /중단 되었으면 전송 생략
                if self.sessions.get(message.channel.id) is not session:
                    return

                if len(reply) > 1950:
                    reply = reply[:1950] + "..."

                await message.channel.send(reply)
                session.add_exchange(message.author.display_name, cleaned_text, reply)

            except StyleEngineError as exc:
                logger.warning("응답 생성 실패: %s", exc)
                await message.channel.send(
                    f"⚠️ 응답을 만들지 못했어요: {exc}\n(계속 오류가 나면 `/중단` 후 다시 시도해 주세요.)"
                )
            except discord.HTTPException as exc:
                logger.warning("디스코드 메시지 전송 실패: %s", exc)


def main() -> None:
    config = load_config()
    bot = StylePersonaBot(config)
    bot.run(config.discord_token)


if __name__ == "__main__":
    main()
