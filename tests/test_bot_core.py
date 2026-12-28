"""핵심 모듈(활동시기 파서, 캐시, 캡처 학습, 메시지 정제, 세션 관리) 단위 테스트."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from bot import _resolve_image_mime
from cache_store import StyleCacheStore
from collector import CollectedMessage, clean_message_content, is_gallery_channel_name
from period_parser import KST, PeriodParseError, parse_activity_period
from session_manager import SessionManager
from config import BotConfig, DEFAULT_GALLERY_KEYWORDS
from style_engine import (
    GeminiStyleEngine,
    StyleProfile,
    _extract_json_block,
    _sample_chronologically,
    _select_representative_examples,
    contains_disallowed_sensitive_terms,
)


def _sample_profile(member_name: str = "민수", period_label: str = "2024-03") -> StyleProfile:
    return StyleProfile(
        member_name=member_name,
        period_label=period_label,
        sample_count=50,
        summary="짧고 유쾌한 반말",
        speech_level="반말",
        sentence_patterns="짧은 문장",
        frequent_expressions=["ㅋㅋㅋ", "ㅇㅇ"],
        tone_and_vibe="장난스러움",
        topics_of_era="게임",
        imitation_rules=["반말 사용"],
        few_shot_examples=["ㅇㅇ 지금 감ㅋㅋ"],
    )


class TestPeriodParser(unittest.TestCase):
    def setUp(self) -> None:
        self.now_kst = datetime(2026, 12, 28, 17, 30, 0, tzinfo=KST)

    def test_all_period(self) -> None:
        p = parse_activity_period("전체", now_kst=self.now_kst)
        self.assertEqual(p.label, "전체 기간")
        self.assertEqual(p.cache_key, "ALL")
        self.assertTrue(p.is_open_ended)
        self.assertIsNone(p.start_utc)
        self.assertIsNone(p.end_utc)

    def test_single_year(self) -> None:
        p = parse_activity_period("2024년", now_kst=self.now_kst)
        self.assertEqual(p.label, "2024년")
        self.assertEqual(p.start_utc, datetime(2023, 12, 31, 15, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(p.end_utc, datetime(2024, 12, 31, 15, 0, 0, tzinfo=timezone.utc))
        self.assertTrue(p.is_fixed_past(self.now_kst.astimezone(timezone.utc)))

    def test_year_month_canonical_cache_key(self) -> None:
        p1 = parse_activity_period("2024-03", now_kst=self.now_kst)
        p2 = parse_activity_period("2024년 3월", now_kst=self.now_kst)
        p3 = parse_activity_period("2024.3", now_kst=self.now_kst)
        self.assertEqual(p1.cache_key, p2.cache_key)
        self.assertEqual(p2.cache_key, p3.cache_key)

    def test_half_and_quarter(self) -> None:
        h1 = parse_activity_period("2024 상반기", now_kst=self.now_kst)
        self.assertEqual(h1.start_utc.astimezone(KST), datetime(2024, 1, 1, 0, 0, tzinfo=KST))
        self.assertEqual(h1.end_utc.astimezone(KST), datetime(2024, 7, 1, 0, 0, tzinfo=KST))

        q3 = parse_activity_period("2024Q3", now_kst=self.now_kst)
        self.assertEqual(q3.label, "2024년 3분기")
        self.assertEqual(q3.start_utc.astimezone(KST), datetime(2024, 7, 1, 0, 0, tzinfo=KST))
        self.assertEqual(q3.end_utc.astimezone(KST), datetime(2024, 10, 1, 0, 0, tzinfo=KST))

    def test_range_and_open_end(self) -> None:
        r = parse_activity_period("2024-01 ~ 2024-06", now_kst=self.now_kst)
        self.assertEqual(r.label, "2024-01 ~ 2024-06")
        self.assertEqual(r.start_utc.astimezone(KST), datetime(2024, 1, 1, 0, 0, tzinfo=KST))
        self.assertEqual(r.end_utc.astimezone(KST), datetime(2024, 7, 1, 0, 0, tzinfo=KST))

        r_now = parse_activity_period("2026-06 ~ 현재", now_kst=self.now_kst)
        self.assertEqual(r_now.label, "2026-06 ~ 현재")
        self.assertTrue(r_now.is_open_ended)
        self.assertEqual(r_now.end_utc.astimezone(KST), self.now_kst)

    def test_natural_korean_suffixes_and_year_ranges(self) -> None:
        cases = [
            "2020~2023전체",
            "2020~2023 전체",
            "2020년~2023년 전체",
            "2020-2023",
            "2020년에서 2023년까지",
            "2020부터 2023까지",
            "2020초~2023말",
        ]
        expected_start = datetime(2020, 1, 1, 0, 0, tzinfo=KST)
        expected_end = datetime(2024, 1, 1, 0, 0, tzinfo=KST)
        expected_key = parse_activity_period("2020 ~ 2023", now_kst=self.now_kst).cache_key
        for raw in cases:
            p = parse_activity_period(raw, now_kst=self.now_kst)
            self.assertEqual(p.start_utc.astimezone(KST), expected_start, msg=raw)
            self.assertEqual(p.end_utc.astimezone(KST), expected_end, msg=raw)
            self.assertEqual(p.cache_key, expected_key, msg=raw)

        single = parse_activity_period("2023전체", now_kst=self.now_kst)
        self.assertEqual(single.start_utc.astimezone(KST), datetime(2023, 1, 1, 0, 0, tzinfo=KST))
        self.assertEqual(single.end_utc.astimezone(KST), datetime(2024, 1, 1, 0, 0, tzinfo=KST))

    def test_recent_relative_stable_cache_key(self) -> None:
        p1 = parse_activity_period("최근 3개월", now_kst=self.now_kst)
        p2 = parse_activity_period("최근 3달", now_kst=self.now_kst + timedelta(hours=2))
        self.assertEqual(p1.cache_key, "RECENT:3M")
        self.assertEqual(p1.cache_key, p2.cache_key)
        self.assertFalse(p1.is_fixed_past(self.now_kst.astimezone(timezone.utc)))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(PeriodParseError):
            parse_activity_period("이상한문자열", now_kst=self.now_kst)
        with self.assertRaises(PeriodParseError):
            parse_activity_period("2024-06 ~ 2024-01", now_kst=self.now_kst)
        with self.assertRaises(PeriodParseError):
            parse_activity_period("2024-13", now_kst=self.now_kst)


class TestCollectorAndImageMime(unittest.TestCase):
    def test_clean_message_preserves_style_and_resolves_mentions(self) -> None:
        fake_msg = SimpleNamespace(
            content="야 <@123> 오늘 겜 ㄱㄱ?? <:pepe_happy:99999> ㅋㅋㅋ",
            mentions=[SimpleNamespace(id=123, display_name="철수")],
            role_mentions=[],
            channel_mentions=[],
        )
        cleaned = clean_message_content(fake_msg)
        self.assertEqual(cleaned, "야 @철수 오늘 겜 ㄱㄱ?? :pepe_happy: ㅋㅋㅋ")

    def test_url_only_message_is_filtered(self) -> None:
        fake_msg = SimpleNamespace(
            content="https://example.com/test",
            mentions=[],
            role_mentions=[],
            channel_mentions=[],
        )
        self.assertIsNone(clean_message_content(fake_msg))

    def test_resolve_image_mime(self) -> None:
        self.assertEqual(
            _resolve_image_mime(SimpleNamespace(content_type="image/png; charset=utf-8", filename="cap.png")),
            "image/png",
        )
        self.assertEqual(
            _resolve_image_mime(SimpleNamespace(content_type=None, filename="kakao_chat.JPG")),
            "image/jpeg",
        )
        self.assertIsNone(
            _resolve_image_mime(SimpleNamespace(content_type="application/pdf", filename="doc.pdf"))
        )

    def test_gallery_channel_name_detection(self) -> None:
        self.assertTrue(is_gallery_channel_name("박제", DEFAULT_GALLERY_KEYWORDS))
        self.assertTrue(is_gallery_channel_name("📸-박제실", DEFAULT_GALLERY_KEYWORDS))
        self.assertTrue(is_gallery_channel_name("상태메시지-갤러리", DEFAULT_GALLERY_KEYWORDS))
        self.assertTrue(is_gallery_channel_name("상태메시지 갤러리", DEFAULT_GALLERY_KEYWORDS))
        self.assertTrue(is_gallery_channel_name("상메_어록", DEFAULT_GALLERY_KEYWORDS))
        self.assertFalse(is_gallery_channel_name("일반채팅", DEFAULT_GALLERY_KEYWORDS))
        self.assertFalse(is_gallery_channel_name("공지사항", DEFAULT_GALLERY_KEYWORDS))


class TestCacheStoreAndCaptureMessages(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_cache.db")
        self.store = StyleCacheStore(db_path=self.db_path)
        self.now_kst = datetime(2026, 12, 28, 17, 30, 0, tzinfo=KST)
        self.now_utc = self.now_kst.astimezone(timezone.utc)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_fixed_period_cache_hit_and_popularity(self) -> None:
        p_save = parse_activity_period("2024-03", now_kst=self.now_kst)
        p_lookup = parse_activity_period("2024년 3월", now_kst=self.now_kst)

        saved = self.store.save_profile(
            guild_id=1,
            member_id=10,
            member_name="민수",
            period=p_save,
            profile=_sample_profile("민수", "2024-03"),
            discord_message_count=40,
            capture_message_count=10,
            now_utc=self.now_utc,
        )
        self.assertEqual(saved.hit_count, 1)
        self.assertTrue(saved.is_fixed_period)

        # 60일 뒤에도 고정 과거 기간 캐시는 적중해야 함
        hit = self.store.get_cached_profile(
            guild_id=1,
            member_id=10,
            period=p_lookup,
            now_utc=self.now_utc + timedelta(days=60),
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit.hit_count, 2)
        self.assertEqual(hit.profile.summary, "짧고 유쾌한 반말")

        # 두 번째 인기 항목 저장 후 인기 순위 확인
        p_other = parse_activity_period("2023", now_kst=self.now_kst)
        self.store.save_profile(
            guild_id=1,
            member_id=20,
            member_name="영희",
            period=p_other,
            profile=_sample_profile("영희", "2023년"),
            now_utc=self.now_utc,
        )
        popular = self.store.get_popular_entries(guild_id=1, limit=5)
        self.assertEqual(len(popular), 2)
        self.assertEqual(popular[0].member_name, "민수")
        self.assertEqual(popular[0].hit_count, 2)

    def test_open_period_ttl_expiration(self) -> None:
        p_recent = parse_activity_period("최근 3개월", now_kst=self.now_kst)
        self.store.save_profile(
            guild_id=1,
            member_id=10,
            member_name="민수",
            period=p_recent,
            profile=_sample_profile("민수", "최근 3개월"),
            now_utc=self.now_utc,
        )

        hit_within_ttl = self.store.get_cached_profile(
            guild_id=1,
            member_id=10,
            period=p_recent,
            open_ttl_hours=24,
            now_utc=self.now_utc + timedelta(hours=12),
        )
        self.assertIsNotNone(hit_within_ttl)

        miss_after_ttl = self.store.get_cached_profile(
            guild_id=1,
            member_id=10,
            period=p_recent,
            open_ttl_hours=24,
            now_utc=self.now_utc + timedelta(hours=25),
        )
        self.assertIsNone(miss_after_ttl)

    def test_capture_messages_overlap_and_invalidate_cache(self) -> None:
        p_mar = parse_activity_period("2024-03", now_kst=self.now_kst)
        self.store.save_profile(
            guild_id=1,
            member_id=10,
            member_name="민수",
            period=p_mar,
            profile=_sample_profile("민수", "2024-03"),
            now_utc=self.now_utc,
        )

        # 캡처 저장 시 중복 제거 + 기존 프로필 캐시 무효화 확인
        inserted = self.store.save_capture_messages(
            guild_id=1,
            member_id=10,
            period=p_mar,
            utterances=["야 오늘 치킨 ㄱㄱㅋㅋ", "야 오늘 치킨 ㄱㄱㅋㅋ", "배고파 뒤지겠네"],
            source_filename="kakao.png",
            uploaded_by="영희",
            now_utc=self.now_utc,
        )
        self.assertEqual(inserted, 2)
        self.assertIsNone(
            self.store.get_cached_profile(guild_id=1, member_id=10, period=p_mar, now_utc=self.now_utc)
        )

        # 2024 상반기 / 2024년 / 전체 요청 시 2024-03 캡처가 포함되고, 2025년에는 미포함
        p_h1 = parse_activity_period("2024 상반기", now_kst=self.now_kst)
        p_all = parse_activity_period("전체", now_kst=self.now_kst)
        p_2025 = parse_activity_period("2025", now_kst=self.now_kst)

        self.assertEqual(len(self.store.get_capture_messages(guild_id=1, member_id=10, period=p_h1)), 2)
        self.assertEqual(len(self.store.get_capture_messages(guild_id=1, member_id=10, period=p_all)), 2)
        self.assertEqual(len(self.store.get_capture_messages(guild_id=1, member_id=10, period=p_2025)), 0)

    def test_server_lore_crud_and_private_file_merge(self) -> None:
        lore_file = os.path.join(self.tmpdir.name, "lore.txt")
        with open(lore_file, "w", encoding="utf-8") as f:
            f.write("# 주석 줄은 무시\n별명 A는 B라는 밈이 있음\n\n")

        lid = self.store.add_lore(
            guild_id=1,
            content="커피를 엄청 좋아함",
            added_by="영희",
            target_member_id=10,
            target_label="민수",
            now_utc=self.now_utc,
        )
        self.assertGreater(lid, 0)
        self.assertEqual(len(self.store.list_lore(1)), 1)

        texts = self.store.get_lore_texts(
            guild_id=1,
            target_member_id=10,
            extra_file_path=lore_file,
        )
        self.assertEqual(len(texts), 2)
        self.assertIn("별명 A는 B라는 밈이 있음", texts[0])
        self.assertIn("[민수 - 현재 말투 대상] 커피를 엄청 좋아함", texts[1])

        engine = GeminiStyleEngine(api_key="dummy-key-for-unit-test")
        prompt = engine.build_system_instruction(_sample_profile(), server_lore=texts)
        self.assertIn("[서버 배경지식 / 구성원 별명·관계·밈 맥락]", prompt)
        self.assertIn("커피를 엄청 좋아함", prompt)

        self.assertTrue(self.store.delete_lore(1, lid))
        self.assertEqual(len(self.store.list_lore(1)), 0)

    def test_scanned_gallery_attachment_tracking(self) -> None:
        self.assertEqual(self.store.get_scanned_attachment_ids(1, 10), set())
        self.store.mark_gallery_image_scanned(
            guild_id=1,
            member_id=10,
            attachment_id=999001,
            channel_name="박제",
            extracted_count=3,
            now_utc=self.now_utc,
        )
        self.store.mark_gallery_image_scanned(
            guild_id=1,
            member_id=10,
            attachment_id=999002,
            channel_name="상태메시지-갤러리",
            extracted_count=0,
            now_utc=self.now_utc,
        )
        self.assertEqual(self.store.get_scanned_attachment_ids(1, 10), {999001, 999002})
        self.assertEqual(self.store.get_scanned_attachment_ids(1, 20), set())


class TestSessionAndStyleHelpers(unittest.TestCase):
    def test_profile_serialization_round_trip(self) -> None:
        profile = _sample_profile()
        restored = StyleProfile.from_dict(profile.to_dict())
        self.assertEqual(restored, profile)

    def test_session_lifecycle_and_history_cap(self) -> None:
        mgr = SessionManager(max_history=4)
        profile = _sample_profile("민수", "2024년")

        session = mgr.start(
            channel_id=100,
            guild_id=1,
            target_member_id=2,
            target_member_name="민수",
            started_by_name="영희",
            profile=profile,
        )
        self.assertIs(mgr.get(100), session)

        for i in range(5):
            session.add_exchange("영희", f"안녕 {i}", f"어 {i}ㅋㅋ")

        self.assertEqual(session.reply_count, 5)
        self.assertEqual(len(session.get_history_snapshot()), 4)
        self.assertEqual(session.get_history_snapshot()[0].text, "[영희]: 안녕 3")

        stopped = mgr.stop(100)
        self.assertIs(stopped, session)
        self.assertIsNone(mgr.get(100))

    def test_extract_json_block_and_examples(self) -> None:
        parsed = _extract_json_block('```json\n{"summary": "테스트"}\n```')
        self.assertEqual(parsed["summary"], "테스트")

        msgs = [
            CollectedMessage(
                content=f"메시지 번호 {i} 입니다ㅋㅋ",
                created_at=datetime(2020, 1, 1, tzinfo=KST) + timedelta(days=i),
                channel_name="general",
            )
            for i in range(1000)
        ]
        sampled = _sample_chronologically(msgs, 800)
        self.assertEqual(len(sampled), 800)
        self.assertEqual(sampled[0].content, "메시지 번호 0 입니다ㅋㅋ")
        self.assertEqual(sampled[-1].content, "메시지 번호 999 입니다ㅋㅋ")

        selected = _select_representative_examples(msgs, max_examples=100)
        self.assertEqual(len(selected), 100)

        # 채팅 1,000개 + 박제/갤러리 캡처 20개가 섞여도 캡처 발화가 묻히지 않고 보장되는지 확인
        gallery_msgs = [
            CollectedMessage(
                content=f"박제 레전드 어록 {i}ㅋㅋ",
                created_at=datetime(2021, 5, 1, tzinfo=KST) + timedelta(days=i),
                channel_name="캡처(갤러리:박제(2021-05-01))",
            )
            for i in range(20)
        ]
        blended_sample = _sample_chronologically(msgs + gallery_msgs, 800)
        blended_gallery_cnt = sum(1 for m in blended_sample if "갤러리" in m.channel_name)
        self.assertEqual(len(blended_sample), 800)
        self.assertEqual(blended_gallery_cnt, 20)

        blended_examples = _select_representative_examples(msgs + gallery_msgs, max_examples=100)
        self.assertEqual(len(blended_examples), 100)
        self.assertEqual(sum(1 for t in blended_examples if t.startswith("박제 레전드 어록")), 20)

        cfg = BotConfig("dummy", "dummy")
        self.assertEqual(cfg.max_collected_messages, 1000)
        self.assertEqual(cfg.max_scan_per_channel, 10000)
        self.assertEqual(cfg.max_analysis_messages, 800)
        self.assertEqual(cfg.max_few_shot_examples, 100)

    def test_system_instruction_contains_profile_and_examples(self) -> None:
        engine = GeminiStyleEngine(api_key="dummy-key-for-unit-test")
        self.assertEqual(engine.model, "gemini-3.5-flash-lite")
        profile = _sample_profile("민수", "2024-03")
        prompt = engine.build_system_instruction(profile)
        self.assertIn("민수", prompt)
        self.assertIn("2024-03", prompt)
        self.assertIn("ㅇㅇ 지금 감ㅋㅋ", prompt)

    def test_deprecated_model_auto_fallback(self) -> None:
        import asyncio

        engine = GeminiStyleEngine(api_key="dummy-key-for-unit-test", model="gemini-2.5-flash")
        calls = []

        async def fake_generate_content(*, model, contents, config):
            calls.append(model)
            if model == "gemini-2.5-flash":
                raise RuntimeError("404 NOT_FOUND: This model models/gemini-2.5-flash is no longer available")
            return SimpleNamespace(text="ㅇㅇ 알겠음ㅋㅋ")

        engine._client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
        )
        loop = asyncio.new_event_loop()
        try:
            reply = loop.run_until_complete(
                engine.generate_reply(_sample_profile(), [], "영희", "밥 먹었어?")
            )
        finally:
            loop.close()
        self.assertEqual(reply, "ㅇㅇ 알겠음ㅋㅋ")
        self.assertEqual(calls, ["gemini-2.5-flash", "gemini-3.5-flash-lite"])
        self.assertEqual(engine.model, "gemini-3.5-flash-lite")

    def test_transient_503_auto_retry_succeeds(self) -> None:
        import asyncio

        engine = GeminiStyleEngine(
            api_key="dummy-key-for-unit-test",
            model="gemini-3.5-flash-lite",
            retry_delays=(0.0, 0.0, 0.0),
        )
        attempts = {"count": 0}

        async def fake_generate_content(*, model, contents, config):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
            return SimpleNamespace(text="재시도 성공ㅋㅋ")

        engine._client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
        )
        loop = asyncio.new_event_loop()
        try:
            reply = loop.run_until_complete(
                engine.generate_reply(_sample_profile(), [], "영희", "테스트")
            )
        finally:
            loop.close()

        self.assertEqual(reply, "재시도 성공ㅋㅋ")
        self.assertEqual(attempts["count"], 3)

    def test_sensitive_external_slang_filter_and_safe_regeneration(self) -> None:
        import asyncio

        # 일상 채팅(동사 '보지/자지', 명사 '사정' 포함)은 통과, 외부 혐오/성적 표현은 감지
        self.assertFalse(contains_disallowed_sensitive_terms("오늘 저녁 뭐 먹지ㅋㅋ 치킨 ㄱㄱ"))
        self.assertFalse(contains_disallowed_sensitive_terms("주말에 영화 보지 뭐ㅋㅋ 일찍 자지 왜 안 자"))
        self.assertFalse(contains_disallowed_sensitive_terms("개인 사정 있어서 오늘은 못 감"))
        self.assertTrue(contains_disallowed_sensitive_terms("야 통구이 같은 소리 하지마"))
        self.assertTrue(contains_disallowed_sensitive_terms("야동 보자ㅋㅋ"))

        engine = GeminiStyleEngine(
            api_key="dummy-key-for-unit-test",
            model="gemini-3.5-flash-lite",
            retry_delays=(0.0,),
        )
        calls = {"count": 0}

        async def fake_generate_content(*, model, contents, config):
            calls["count"] += 1
            if calls["count"] == 1:
                return SimpleNamespace(text="야 통구이 먹으러 가자ㅋㅋ")
            return SimpleNamespace(text="오늘 저녁에 치킨 먹으러 가자ㅋㅋ")

        engine._client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
        )
        loop = asyncio.new_event_loop()
        try:
            reply = loop.run_until_complete(
                engine.generate_reply(_sample_profile(), [], "영희", "저녁 뭐 먹지?")
            )
        finally:
            loop.close()

        self.assertEqual(calls["count"], 2)
        self.assertEqual(reply, "오늘 저녁에 치킨 먹으러 가자ㅋㅋ")
        self.assertFalse(contains_disallowed_sensitive_terms(reply))

        # 채팅 학습 데이터에 원래 있던 단어는 허용되고, 없던 외부 단어만 차단되는지 확인
        self.assertFalse(
            contains_disallowed_sensitive_terms("오늘 야동 얘기 웃겼음", learned_corpus=["어제 야동 드립 쳤음"])
        )
        self.assertTrue(
            contains_disallowed_sensitive_terms("통구이 드립", learned_corpus=["오늘 밥 뭐먹지ㅋㅋ"])
        )

    def test_empty_response_auto_recovery_never_errors(self) -> None:
        import asyncio

        engine = GeminiStyleEngine(
            api_key="dummy-key-for-unit-test",
            model="gemini-3.5-flash-lite",
            retry_delays=(0.0,),
        )
        calls = {"count": 0}

        async def fake_generate_content(*, model, contents, config):
            calls["count"] += 1
            if calls["count"] == 1:
                return SimpleNamespace(text="", candidates=[])
            return SimpleNamespace(text="아 그 이름 갑자기 왜 꺼내냐ㅋㅋ")

        engine._client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
        )
        loop = asyncio.new_event_loop()
        try:
            reply = loop.run_until_complete(
                engine.generate_reply(
                    _sample_profile(),
                    [],
                    "영희",
                    "너 민지 알아?",
                    server_lore=["[철수] 민지는 예전 동창 관련 밈"],
                )
            )
        finally:
            loop.close()

        self.assertEqual(calls["count"], 2)
        self.assertEqual(reply, "아 그 이름 갑자기 왜 꺼내냐ㅋㅋ")


if __name__ == "__main__":
    unittest.main()
