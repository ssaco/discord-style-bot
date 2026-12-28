# 디스코드 구성원 말투 학습 & 대화 봇

디스코드 서버 구성원의 특정 활동시기 채팅 기록과 **채팅 캡처 이미지**를 학습·분석해 그 당시 말투로 자연스럽게 대화하며, 한 번 분석한 인기 기간은 **SQLite 캐시**에 저장해 즉시 불러오는 디스코드 봇입니다.

## 주요 기능

- **`/시작 구성원:<유저> 활동시기:<기간> [채널] [캡처이미지] [화자이름] [새로분석]`**
  - 이미 분석해 둔 캐시가 있으면 **대기 없이 즉시** 대화를 시작합니다 (`2024-03`과 `2024년 3월` 등 같은 기간 표현을 자동 정규화해 캐시 적중).
  - 캐시가 없으면 해당 구성원의 디스코드 채널 메시지 + `/캡처학습`으로 저장된 캡처 발화를 합쳐 Google Gemini API(`gemini-3.5-flash-lite`)로 말투를 분석하고 캐시에 저장합니다.
  - 시작 후 해당 채널에 올라오는 모든 메시지에 해당 말투로 자동 응답합니다.
- **`/캡처학습 구성원:<유저> 활동시기:<기간> 이미지1 [이미지2~5] [화자이름]`**
  - 디스코드, 카카오톡 등 채팅 캡처 이미지를 최대 5장까지 한 번에 첨부하면 Gemini Vision이 대상 구성원의 실제 발화만 추출해 영구 저장합니다.
  - 새 캡처가 추가되면 해당 구성원의 기존 캐시가 자동 무효화되어 다음 `/시작` 시 캡처 말투까지 함께 반영됩니다.
- **`/갤러리학습 구성원:<유저> [활동시기] [채널] [화자이름] [최대이미지수]`**
  - `박제`, `상태메시지 갤러리` 등 서버의 캡처 아카이브 채널(텍스트 채널 + 포럼/스레드 포함)에 올라온 대화·상태메시지 캡처본을 Gemini Vision으로 자동 스캔해 채팅 캐시와 동일한 DB(`data/bot_cache.db`)에 기간별로 저장합니다.
  - 한 번 읽은 이미지는 DB에 기록되어 중복 스캔하지 않으며, 이후 같은 기간으로 `/시작`을 실행하면 저장된 갤러리 캐시와 채팅 내용이 자동으로 합쳐져 대화에 반영됩니다.
- **`/인기목록`**
  - 서버에서 자주 요청되어 캐싱된 인기 구성원/활동시기 TOP 10과 누적 요청 횟수를 확인합니다.
- **`/배경지식 추가` · `/배경지식 목록` · `/배경지식 삭제`**
  - 서버 구성원 별명·관계·밈 등 대화 맥락에 필요한 배경지식을 비공개 DB(`data/bot_cache.db`)에 저장해 대화에 자연스럽게 반영합니다.
- **`/중단`**
  - 현재 채널에서 진행 중인 말투 대화를 종료합니다.
- **`/상태`**
  - 현재 채널에서 누구의 어느 시기 말투로 대화 중인지 확인합니다.

### 지원하는 `활동시기` 입력 예시
- 연도: `2024`, `2024년`
- 반기/분기: `2024 상반기`, `2024 하반기`, `2024 1분기`, `2024Q3`
- 연-월: `2024-03`, `2024.03`, `2024년 3월`
- 특정 날짜: `2024-03-15`
- 기간 범위: `2024-01 ~ 2024-06`, `2024-01-01 ~ 2024-03-31`, `2024-06 ~ 현재`
- 최근 기간: `최근 30일`, `최근 2주`, `최근 3개월`, `최근 1년`
- 전체 기간: `전체`

---

## 설치 및 실행 방법

### 1. 디스코드 봇 생성 및 권한 설정
1. [Discord Developer Portal](https://discord.com/developers/applications)에서 새 Application을 생성합니다.
2. **Bot** 탭에서 봇을 생성하고 **Token**을 복사합니다.
3. **Bot -> Privileged Gateway Intents**에서 아래 두 옵션을 반드시 활성화합니다.
   - **SERVER MEMBERS INTENT** (켬)
   - **MESSAGE CONTENT INTENT** (켬 — 과거 메시지 수집 및 실시간 대화에 필수)
4. **OAuth2 -> URL Generator**에서 아래 권한을 체크해 생성된 링크로 서버에 봇을 초대합니다.
   - Scopes: `bot`, `applications.commands`
   - Bot Permissions: `View Channels`, `Send Messages`, `Read Message History`, `Embed Links`

### 2. Gemini API 키 발급
1. [Google AI Studio](https://aistudio.google.com/apikey)에서 무료 API 키를 발급받습니다.

### 3. 환경 설정
`.env.example` 파일을 복사해 `.env` 파일을 만들고 키를 입력합니다.

```powershell
Copy-Item .env.example .env
```

`.env` 파일 예시:
```env
DISCORD_BOT_TOKEN=실제_디스코드_봇_토큰
GEMINI_API_KEY=실제_제미나이_API_키
GEMINI_MODEL=gemini-3.5-flash-lite
GUILD_ID=
CACHE_DB_PATH=data/bot_cache.db
OPEN_PERIOD_CACHE_TTL_HOURS=24
```

### 4. 가상환경 및 패키지 설치 / 실행

```powershell
# 가상환경 생성 (최초 1회)
py -3.9 -m venv .venv

# 패키지 설치
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 봇 실행
.\.venv\Scripts\python.exe bot.py
```

---

## 파일 구조

- `bot.py` — 디스코드 봇 진입점, `/시작` · `/캡처학습` · `/인기목록` · `/중단` · `/상태` 명령어 및 실시간 대화 처리
- `cache_store.py` — SQLite 기반 인기 말투 프로필 캐시 및 캡처 이미지 발화 저장소
- `period_parser.py` — 다양한 한국어/날짜 활동시기 파서 및 정규화 캐시 키 생성
- `collector.py` — 디스코드 채널 기록 실시간 수집 및 메시지 정제
- `style_engine.py` — Gemini API 기반 말투 분석, Gemini Vision 캡처 OCR 추출, 페르소나 대화 엔진
- `session_manager.py` — 채널별 활성 대화 세션 및 히스토리 관리
- `config.py` — `.env` 환경변수 로드
- `tests/test_bot_core.py` — 파서, 캐시, 캡처 매칭, 세션 관리 단위 테스트
