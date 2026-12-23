"""Centralized Traditional Chinese UI labels for Whisper UI."""
# ruff: noqa: RUF001

from __future__ import annotations

# -- Page titles --
PAGE_UPLOAD = "上傳"

# -- Navigation --
NAV_DASHBOARD = "首頁"
NAV_JOBS = "逐字稿"
NAV_COLLAPSE_SIDEBAR = "收合側欄"
NAV_EXPAND_SIDEBAR = "展開側欄"

# -- Dashboard --
DASHBOARD_RECENT_SECTION = "最近完成"
DASHBOARD_HERO_IN_FLIGHT = "進行中"
HOME_ATTENTION_TITLE = "需要處理 {count} 項"
HOME_ACTIVE_COUNT = "{count} 項"
HOME_LANE_TRANSCRIBE = "轉錄"
HOME_LANE_IO = "下載與轉檔"
HOME_QUEUED = "排隊中"
HOME_QUEUED_COUNT = "{count} 個"
HOME_QUEUED_MORE = "還有 {count} 個排隊中"
HOME_PROCESSING_MORE = "還有 {count} 個處理中"
HOME_ATTENTION_MORE = "還有 {count} 項"
HOME_CHECK_TRANSCRIPT = "檢查逐字稿"
HOME_SUMMARY = "摘要"
HOME_ACTIVE = "進行中"
HOME_ACTIVE_SUB = "處理中 {processing}・排隊 {queued}"
HOME_ATTENTION = "需要處理"
HOME_ATTENTION_SUB = "失敗 {failed}・品質警告 {warned}"
HOME_TODAY = "今天完成"
HOME_TODAY_DELTA = "比昨天"
HOME_WEEK = "近 7 日"
HOME_WEEK_SUB = "{count} 份・{hours} 小時"
HOME_DAY_TIP = "{date}（{weekday}）完成 {completed} 份、失敗 {failed} 份"
HOME_ALL_TRANSCRIPTS = "全部逐字稿"
HOME_EMPTY = "轉錄完成的逐字稿會出現在這裡"
# Indexed by date.weekday(): Monday is 0.
WEEKDAYS: tuple[str, ...] = ("一", "二", "三", "四", "五", "六", "日")
# Read after each stage name for screen readers, by stage state.
PROGRESS_STATES: dict[str, str] = {"done": "（完成）", "current": "（進行中 {percent}%）", "pending": ""}
# Stages on a job's progress track, in pipeline order (web/progress_stages.py).
PROGRESS_STAGE_LABELS: dict[str, str] = {
    "download": "下載",
    "convert": "轉檔",
    "transcribe": "轉錄",
    "speakers": "說話者",
    "proofread": "校對",
}

# -- Upload page --
UPLOAD_HEADER = "新增轉錄"
UPLOAD_CHOOSE_FILE = "選擇檔案"
UPLOAD_LANGUAGE = "語言"
UPLOAD_MODEL = "模型"
UPLOAD_MODEL_BREEZE_HINT = "breeze-asr-25 只支援中文與英文，選其他語言或自動偵測時改用 large-v3"
UPLOAD_NUM_SPEAKERS = "說話者人數（0 = 自動偵測）"
UPLOAD_SPEAKER_COUNT = "說話者人數"
UPLOAD_SPEAKER_COUNT_AUTO = "自動判斷"
UPLOAD_SPEAKER_COUNT_N = "{count} 位"
UPLOAD_SETTINGS_GROUP = "轉錄設定"
# Option text that says when to pick the language, instead of a hover tooltip.
UPLOAD_LANGUAGE_OPTIONS: dict[str, str] = {
    "zh": "中文（夾雜英文詞也選這個）",
    "auto": "自動判斷（一句中文、一句英文交替時）",
}
UPLOAD_ENABLE_DIARIZATION = "區分說話者"
UPLOAD_DIARIZATION_UNAVAILABLE = "區分說話者需要管理者先設定 HF_TOKEN"
UPLOAD_CONVERT_TRADITIONAL = "轉為繁體"
UPLOAD_ENABLE_LLM_CORRECTION = "校對錯字"
UPLOAD_LLM_CORRECTION_UNAVAILABLE = "校對錯字需要管理者先設定 OLLAMA_BASE_URL"
UPLOAD_START = "開始轉錄"
UPLOAD_ENQUEUE_FAILED = "提交任務時發生錯誤，請稍後再試"
UPLOAD_NO_FILE = "請先上傳檔案。"
UPLOAD_BATCH_EXCEEDS_LIMIT = "最多一次上傳 {limit} 個檔案，目前已選 {count} 個。"
UPLOAD_TAB_FILES = "檔案"
UPLOAD_MODE_GROUP = "來源"
UPLOAD_CHOOSE_FOLDER = "選擇資料夾"
UPLOAD_NO_SUPPORTED_FILES = "所選檔案中沒有支援的格式。"
UPLOAD_FILE_TOO_LARGE = "檔案「{name}」超過大小限制（{limit}）。"
UPLOAD_REQUEST_TOO_LARGE = "這批檔案合計超過單次上傳上限（{limit}），請分批上傳。"
UPLOAD_INVALID_FILE_CONTENT = "檔案「{name}」不是有效的音訊或影片。"
UPLOAD_SAVE_FAILED = "無法儲存檔案「{name}」，已略過。"
UPLOAD_INVALID_LANGUAGE = "不支援的語言：{value}"
UPLOAD_INVALID_MODEL = "不支援的模型：{value}"
UPLOAD_TAB_URL = "網址"
UPLOAD_URL_PLACEHOLDER = "https://www.youtube.com/watch?v=…"
UPLOAD_URL_LABEL = "每行一個 YouTube、X 或 Google Drive 網址"
# What each pasted line was recognized as, shown before sending.
UPLOAD_URL_KINDS: dict[str, str] = {
    "youtube": "YouTube 影片",
    "playlist": "YouTube 播放清單，會展開成多個項目",
    "x": "X 貼文",
    "drive": "Google Drive",
    "unknown": "無法辨識，送出時會略過",
}
UPLOAD_URL_PLAYLIST_NOT_SUPPORTED = (
    "不支援自動產生的合輯（Mix）或需要登入的播放清單（稍後觀看、喜歡的影片），請提供公開播放清單或單一影片網址。"
)
UPLOAD_URL_PLAYLIST_TOO_LARGE = "播放清單包含 {count} 部影片，超過單次上限 {limit} 部。"
UPLOAD_URL_PLAYLIST_TOO_LARGE_UNKNOWN = "播放清單影片數超過單次上限 {limit} 部。"
UPLOAD_URL_PLAYLIST_EMPTY = "播放清單中沒有可轉錄的影片。"
UPLOAD_URL_PLAYLIST_UNAVAILABLE = "無法讀取播放清單，可能為私人清單或已被刪除。"
UPLOAD_URL_PLAYLIST_FETCH_FAILED = "讀取播放清單失敗，請稍後再試。"
UPLOAD_URL_DISCLAIMER = (
    "請確認您有權下載該影片內容，並遵守相關服務條款（包含 X／Twitter 與 YouTube）。"
    "Google Drive 檔案需設定為「任何人都可檢視」。"
)
UPLOAD_URL_NO_INPUT = "請輸入至少一個網址。"
UPLOAD_URL_EXCEEDS_LIMIT = "最多一次提交 {limit} 個網址，目前已輸入 {count} 個。"
UPLOAD_URL_ALL_INVALID = "所有輸入的網址格式皆無效，請確認為 YouTube、X 或 Google Drive 連結。"
UPLOAD_SECTION_ADVANCED = "進階"
UPLOAD_SUBMIT_STATUS_FILES = "準備轉錄 {count} 個檔案"
UPLOAD_SUBMIT_STATUS_URLS = "準備轉錄 {count} 個網址"
UPLOAD_SUBMIT_STATUS_EMPTY = "先加入檔案或網址"
UPLOAD_SUBMIT_STATUS_SKIPPED = "，已略過 {count} 個不支援的檔案"
UPLOAD_SUBMIT_STATUS_UNKNOWN_URLS = "，其中 {count} 行無法辨識"
UPLOAD_START_FILES = "開始轉錄 {count} 個檔案"
UPLOAD_START_URLS = "開始轉錄 {count} 個網址"
UPLOAD_DROP_TITLE = "拖曳音訊、影片或整個資料夾到這裡"
UPLOAD_PICK_TITLE = "選擇要轉錄的音訊或影片"
UPLOAD_DROP_HINT = "單檔 {size} 以內，一次最多 {count} 個"
UPLOAD_SELECTED_FILES = "已加入的檔案"
UPLOAD_REMOVE_FILE = "移除 {name}"
UPLOAD_TOTAL_SIZE = "合計 {size}，單次上限 {limit}"
UPLOAD_PROGRESS_LABEL = "上傳進度"
UPLOAD_PROGRESS_TEXT = "上傳中 {percent}%"
UPLOAD_CANCEL = "取消上傳"

# -- Jobs page --
JOBS_HEADER = "任務列表"
JOBS_EMPTY = "尚無任務。前往**上傳**頁面提交檔案。"
JOBS_VIEW = "檢視"
JOBS_WAITING = "等待中..."
JOBS_ERROR = "錯誤：{error}"
JOBS_QUALITY_WARNING_BADGE = "品質警告"
JOBS_RETRY = "重試"
JOBS_RETRY_CONFIRM = "確定要重新執行此任務嗎？"
JOBS_RETRY_CONFIRM_BUTTON = "確認重新執行"
JOBS_DELETE = "刪除"
UNDO = "復原"
UNDO_DELETED_ONE = "已刪除「{name}」"
UNDO_DELETED_MANY = "已刪除 {count} 個逐字稿"
UNDO_DELETED_BATCH = "已刪除整個批次"
UNDO_DELETE_FAILED = "刪除沒有完成，項目已放回。"
JOBS_RE_TRANSCRIBE = "重新轉換"
JOBS_RE_TRANSCRIBE_TITLE = "以不同設定重新轉換"
JOBS_RE_TRANSCRIBE_DESC = "保留原本的逐字稿，並使用新設定建立一個新版本，無須重新上傳音檔。"
JOBS_RE_TRANSCRIBE_SUBMIT = "建立新版本"
JOBS_RE_TRANSCRIBE_SUCCESS = "已建立新版本並開始轉換"
JOBS_RE_TRANSCRIBE_FAILED = "重新轉換失敗，請稍後再試。"
JOBS_RE_TRANSCRIBE_SOURCE_GONE = "原始音檔已被清理，無法重新轉換，請重新上傳。"
JOBS_VERSION_BADGE = "重新轉換版本"
JOBS_BATCH_LABEL = "批次上傳（{count} 個檔案）"
JOBS_BATCH_LABEL_TITLED = "{title}（{count} 部影片）"
JOBS_BATCH_PROGRESS = "{completed}/{total} 已完成"
JOBS_BATCH_TOGGLE_LABEL = "展開或收合此批次"
JOBS_BATCH_RETRY_ALL = "全部重試"
JOBS_BATCH_RETRY_ALL_CONFIRM = "確定要重新執行此批次中所有失敗的任務嗎？"
JOBS_BATCH_RETRY_ALL_CONFIRM_BUTTON = "確認全部重試"
JOBS_BATCH_DELETE_ALL = "全部刪除"
JOBS_BATCH_DOWNLOAD = "批次下載"
JOBS_BATCH_DOWNLOAD_FORMAT = "選擇匯出格式"
JOBS_BATCH_DOWNLOAD_BUTTON = "下載 ZIP"
JOBS_FILTER_ALL = "全部"
JOBS_EMPTY_FILTERED = "沒有符合篩選條件的任務。"
JOBS_PAGE_INFO = "第 {current} / {total} 頁（共 {count} 個任務）"
JOBS_PAGE_PREV = "上一頁"
JOBS_PAGE_NEXT = "下一頁"
JOBS_STALE_ERROR = "任務逾時或 Worker 異常終止"
JOBS_TIMEOUT_ERROR = "任務總執行時間超出上限（{seconds} 秒），音檔可能過長或裝置繁忙，請調整 JOB_TIMEOUT_MAX 後重試"
# Per-stage generic failure messages shown to the user. The raw exception text
# (which can carry ffmpeg / whisper-cli stderr and internal filesystem paths)
# is logged server-side only; the user sees which stage failed, not the detail.
JOBS_STAGE_FAILED_DOWNLOAD = "媒體下載失敗，請確認來源網址後重試。"
JOBS_STAGE_FAILED_PREPROCESS = "音訊前處理失敗，檔案可能損毀或格式不支援。"
JOBS_STAGE_FAILED_TRANSCRIPTION = "轉錄失敗，請稍後重試。"
JOBS_STAGE_FAILED_ALIGNMENT = "字詞對齊失敗，請稍後重試。"
JOBS_STAGE_FAILED_DIARIZATION = "語者分離失敗，請稍後重試。"
JOBS_STAGE_FAILED_GENERIC = "任務處理失敗，請稍後重試。"
JOBS_INTERRUPTED_ERROR = "處理程序中斷，可能是服務重新啟動或記憶體不足，請重試。"
JOBS_SEARCH_PLACEHOLDER = "搜尋檔案名稱或網址..."
JOBS_INLINE_EXPORT = "匯出"
JOBS_SELECT_ROW = "選取此任務"
JOBS_BULK_SELECTED = "已選 {count} 項"
JOBS_BULK_CLEAR_SELECTION = "取消選取"
JOBS_BULK_RETRY = "批次重試"
JOBS_BULK_DELETE = "批次刪除"
JOBS_BULK_EXPORT = "批次匯出"
JOBS_BULK_CONFIRM_RETRY = "確定要重新執行選取的 {count} 個任務嗎？"
JOBS_BULK_SUCCESS = "已處理 {count} 個任務"
JOBS_BULK_PARTIAL = "已處理 {ok} 個任務，{failed} 個失敗"
JOBS_BULK_RETRY_HINT = "請選取至少一個失敗的任務"
JOBS_BULK_EXPORT_HINT = "請選取至少一個已完成的任務"

# -- Viewer page --
VIEWER_NOT_FOUND_TITLE = "找不到這份逐字稿"
VIEWER_NOT_FOUND_HINT = "它可能已被刪除，或你沒有檢視權限。"
VIEWER_BACK_HOME = "回到首頁"
VIEWER_ALL_TRANSCRIPTS = "查看全部逐字稿"
VIEWER_IN_PROGRESS = "還在轉錄"
VIEWER_IN_PROGRESS_HINT = "完成後這裡會自動顯示逐字稿，不需要重新整理。"
VIEWER_FAILED = "轉錄失敗"
VIEWER_RESULT_MISSING_TITLE = "讀不到「{name}」的逐字稿檔案"
VIEWER_RESULT_MISSING_HINT = "檔案可能還在寫入或已損毀，重新載入通常可以解決。"
VIEWER_RELOAD = "重新載入"
VIEWER_METADATA = "時長：{minutes}分{seconds}秒 | 段落：{segments} | 語言：{language}"
VIEWER_NO_SEGMENTS = "轉錄結果中無段落資料。"
VIEWER_SEARCH_PLACEHOLDER = "搜尋逐字稿"
VIEWER_SEARCH_NO_RESULTS = "找不到符合的段落"
VIEWER_SEARCH_PREVIOUS = "上一筆"
VIEWER_SEARCH_NEXT = "下一筆"
# Texts static/transcript.js shows beside the search box.
VIEWER_SEARCH_TEXTS: dict[str, str] = {
    "count": "第 {n}／{total} 筆",
    "none": VIEWER_SEARCH_NO_RESULTS,
    "onEnter": "段落較多，按 Enter 開始搜尋",
}
VIEWER_COPY = "複製全文"
VIEWER_COPIED = "已複製"
VIEWER_DOWNLOAD = "下載"
VIEWER_DOWNLOAD_FORMATS = "下載格式"
# What each export format is for, shown under its name in the download menu.
VIEWER_FORMAT_HINTS: dict[str, str] = {
    "srt": "字幕檔，影片剪輯軟體通用",
    "vtt": "網頁影片字幕",
    "txt": "純文字，含說話者",
    "json": "含時間與說話者的結構化資料",
    "docx": "Word 文件，方便整理紀錄",
}
VIEWER_MEDIA_VIDEO = "原始影片"
VIEWER_MEDIA_AUDIO = "原始音訊"
VIEWER_SPEAKER_COUNT = "{count} 位說話者"
VIEWER_SEGMENT_COUNT = "{count} 段"
VIEWER_COMPLETED_AT = "完成時間"
VIEWER_MORE = "更多動作"
VIEWER_RETRANSCRIBE = "以其他設定重新轉錄"
VIEWER_RETRANSCRIBE_HINT = "保留這份，另外建立新版本"
VIEWER_RETRANSCRIBE_SOURCE_GONE = "原始音訊已不在伺服器上，要重新上傳才能再轉錄"
VIEWER_DELETE = "刪除這份逐字稿"
VIEWER_DELETE_HINT = "{seconds} 秒內可以復原"
VIEWER_DELETED = "這份逐字稿已刪除"
VIEWER_NO_SPEECH = "沒有辨識到語音"
VIEWER_NO_SPEECH_HINT = "這段音訊可能是靜音或音樂，或語言設定與內容不符（目前：{language}）。"
VIEWER_COPY_SEGMENT = "複製此段"
VIEWER_SOURCE_URL = "來源影片"
VIEWER_DOWNLOAD_MEDIA = "下載影片"
VIEWER_SHORTCUTS_TITLE = "鍵盤捷徑"
VIEWER_SHORTCUTS_FOCUS_SEARCH = "聚焦搜尋"
VIEWER_SHORTCUTS_NAV = "上一段／下一段"
VIEWER_SHORTCUTS_COPY = "複製目前段落"
VIEWER_SHORTCUTS_CLEAR = "清除搜尋"
VIEWER_SHORTCUTS_MATCHES = "下一筆／上一筆搜尋結果"
VIEWER_SHORTCUTS_PLAY_PAUSE = "播放／暫停"
VIEWER_SHORTCUTS_SEEK = "快退／快進 5 秒"
VIEWER_PLAYER_UNAVAILABLE = "您的瀏覽器不支援播放此媒體格式。"
VIEWER_SEEK_TO = "跳至此時間點"
VIEWER_PLAYER = "播放器"
VIEWER_PLAY = "播放"
VIEWER_PAUSE = "暫停"
VIEWER_BACK_5 = "倒退 5 秒"
VIEWER_FORWARD_5 = "快轉 5 秒"
VIEWER_FOLLOW = "跟著捲動"
VIEWER_TIMELINE = "播放位置與說話者時間軸"
VIEWER_TIMELINE_STATIC = "說話者時間軸，選擇位置會跳到該段"
VIEWER_SPEAKERS = "說話者"
VIEWER_SPEAKERS_TIME = "發言時間"
VIEWER_SPEAKERS_FOLD = "{count} 位"
VIEWER_SPEAKERS_OTHER = "其他 {count} 位"
VIEWER_ALL_SPEAKERS_HIDDEN = "所有說話者都被隱藏了，請在「說話者」勾選至少一位。"
VIEWER_MEDIA_GONE = "原始音訊已不在伺服器上，無法播放；逐字稿與匯出不受影響。"
VIEWER_SHARE = "分享"
VIEWER_SHARE_LINK_CREATED = "已產生分享連結"
VIEWER_SHARED = "已分享"
VIEWER_SHARE_DESC = "建立一個不需登入就能開啟的連結，對方可以閱讀逐字稿並播放音訊。"
VIEWER_SHARE_CREATE = "建立分享連結"
VIEWER_SHARE_URL = "任何拿到連結的人都能開啟"
VIEWER_SHARE_COPY = "複製"
VIEWER_SHARE_REVOKE = "取消分享"
VIEWER_SHARE_REVOKE_TITLE = "取消分享？"
VIEWER_SHARE_REVOKE_DESC = "這個連結會永久失效。之後再分享，會產生新的連結。"
VIEWER_SHARE_KEEP = "保留連結"
VIEWER_SHARED_TITLE = "共享逐字稿：{name}"
VIEWER_SHARED_BADGE = "共享逐字稿"

# -- Toast --
TOAST_UPLOAD_SUCCESS = "已提交 {count} 個任務"
TOAST_URL_SKIPPED = "，略過 {count} 個無效網址"
TOAST_FILE_SKIPPED = "，略過 {count} 個無效檔案"
TOAST_URL_DEDUPED = "，移除 {count} 個重複網址"
TOAST_UPLOAD_FAILED = "，{count} 個任務提交失敗"
TOAST_NETWORK_ERROR = "網路連線錯誤，請稍後再試"
TOAST_ACTION_FAILED = "操作失敗，請稍後再試"

# -- Theme --
THEME_TOGGLE_LIGHT = "淺色模式"
THEME_TOGGLE_DARK = "深色模式"

# -- Dialog --
DIALOG_CANCEL = "取消"
DIALOG_CONFIRM = "確認"

# -- Authentication --
AUTH_LOGIN_HEADER = "登入"
AUTH_LOGIN_DESCRIPTION = "請輸入您的帳號與密碼。"
AUTH_USERNAME = "使用者名稱"
AUTH_USERNAME_HELP = "3-32 字元，僅允許英文字母、數字、底線與連字號"
AUTH_PASSWORD = "密碼"
AUTH_PASSWORD_HELP = "至少 8 個字元"
AUTH_LOGIN_BUTTON = "登入"
AUTH_LOGOUT_BUTTON = "登出"
AUTH_REGISTER_HEADER = "註冊帳號"
AUTH_REGISTER_DESCRIPTION = "建立新帳號以開始使用 Whisper UI。"
AUTH_REGISTER_BUTTON = "建立帳號"
AUTH_BOOTSTRAP_HEADER = "建立管理員帳號"
AUTH_BOOTSTRAP_DESCRIPTION = "首次使用，請建立第一個管理員帳號。此帳號將擁有人員管理與檢視所有任務的權限。"
AUTH_BOOTSTRAP_WARNING = "你正在建立系統第一個管理員帳號，請妥善保管登入資訊。"
AUTH_PASSWORD_SHOW = "顯示密碼"
AUTH_PASSWORD_HIDE = "隱藏密碼"
AUTH_LOGIN_FAILED = "帳號或密碼錯誤，請再試一次。"
AUTH_ACCOUNT_INACTIVE = "此帳號已停用，請聯絡管理員。"
# Admin-facing (an authorised admin may be told a name is taken).
AUTH_USERNAME_TAKEN = "此使用者名稱已被使用，請選擇另一個。"
# Public self-service registration: deliberately does NOT confirm whether the
# username exists, so /register is not a username-enumeration oracle. The
# server log still records the real reason for operators.
AUTH_REGISTER_UNAVAILABLE = "無法完成註冊，請改用其他名稱或稍後再試。"
AUTH_USERNAME_INVALID = "使用者名稱格式無效（3-32 字元，僅英文字母、數字、底線與連字號）。"
AUTH_PASSWORD_TOO_SHORT = "密碼長度至少 8 個字元。"
AUTH_LOGIN_LINK = "已有帳號？前往登入"
AUTH_REGISTER_LINK = "尚未有帳號？前往註冊"
AUTH_SIGNED_IN_AS = "登入身分：{username}"
AUTH_ADMIN_BADGE = "管理員"
AUTH_RATE_LIMITED = "嘗試次數過多，請於 {minutes} 分鐘後再試。"
AUTH_REGISTER_RATE_LIMITED = "註冊次數過多，請稍後再試。"
AUTH_FORM_TOO_LARGE = "送出的資料過大，請重新填寫。"

# -- Admin --
ADMIN_USERS_HEADER = "使用者管理"
ADMIN_USERS_DESCRIPTION = (
    "新增、停用、變更權限或重設密碼。停用或重設密碼會立即作廢該使用者所有 session，重設密碼也會撤銷其 API 金鑰。"
)
ADMIN_USER_COL_USERNAME = "使用者"
ADMIN_USER_COL_ROLE = "角色"
ADMIN_USER_COL_STATUS = "狀態"
ADMIN_USER_COL_CREATED = "建立時間"
ADMIN_USER_COL_JOBS = "任務數"
ADMIN_USER_COL_ACTIONS = "操作"
ADMIN_USER_ROLE_ADMIN = "管理員"
ADMIN_USER_ROLE_USER = "一般使用者"
ADMIN_USER_STATUS_ACTIVE = "啟用"
ADMIN_USER_STATUS_INACTIVE = "停用"
ADMIN_ACTION_DEACTIVATE = "停用"
ADMIN_ACTION_ACTIVATE = "啟用"
ADMIN_ACTION_PROMOTE = "升為管理員"
ADMIN_ACTION_DEMOTE = "撤銷管理員"
ADMIN_ACTION_RESET_PASSWORD = "重設密碼"
ADMIN_ADD_USER_HEADER = "新增使用者"
ADMIN_ADD_USER_SUBMIT = "建立帳號"
ADMIN_RESET_PASSWORD_HEADER = "重設 {username} 的密碼"
ADMIN_RESET_PASSWORD_SUBMIT = "確認重設"
ADMIN_LAST_ADMIN_ERROR = "系統至少需要一位啟用中的管理員，無法執行此操作。"
ADMIN_SELF_ACTION_ERROR = "不能對自己執行此操作。"
ADMIN_USER_NOT_FOUND_ERROR = "找不到指定的使用者，可能已被刪除。"
ADMIN_JOBS_HEADER = "所有任務"
ADMIN_JOBS_DESCRIPTION = "顯示系統中所有使用者的任務（包含沒有擁有者的歷史資料）。"
ADMIN_JOBS_OWNER_UNKNOWN = "（無擁有者）"
ADMIN_NAV_USERS = "使用者"
ADMIN_NAV_JOBS = "所有任務"

# -- API Keys --
NAV_API_KEYS = "API 金鑰"
API_KEYS_HEADER = "API 金鑰"
API_KEYS_DESCRIPTION = "產生 API 金鑰，讓程式或 AI 代理透過 API 上傳檔案並取得逐字稿。"
API_KEYS_NAME = "名稱"
API_KEYS_KEY_PREFIX = "金鑰前綴"
API_KEYS_STATUS = "狀態"
API_KEYS_CREATED = "建立時間"
API_KEYS_LAST_USED = "最後使用"
API_KEYS_NEVER_USED = "從未使用"
API_KEYS_ACTIONS = "操作"
API_KEYS_ACTIVE = "啟用"
API_KEYS_REVOKED = "已撤銷"
API_KEYS_REVOKE = "撤銷"
API_KEYS_CREATE = "產生金鑰"
API_KEYS_CREATE_HEADER = "產生新的 API 金鑰"
API_KEYS_NAME_PLACEHOLDER = "例如：我的 AI 助手"
API_KEYS_CREATED_SUCCESS = "API 金鑰已產生，請複製並妥善保存——此金鑰只會顯示一次。"
API_KEYS_REVOKED_SUCCESS = "API 金鑰已撤銷。"
API_KEYS_EMPTY = "尚未產生任何 API 金鑰。"
API_KEYS_COPY = "複製金鑰"
API_KEYS_COPIED = "已複製！"
API_KEYS_USAGE_TITLE = "使用方式"
API_KEYS_USAGE_UPLOAD = "上傳檔案"
API_KEYS_USAGE_POLL = "查詢結果"


# -- Status display --
STATUS_LABELS: dict[str, str] = {
    "pending": "等待中",
    "queued": "排隊中",
    "processing": "處理中",
    "completed": "已完成",
    "failed": "失敗",
}
