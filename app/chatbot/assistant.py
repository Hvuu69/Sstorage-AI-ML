"""Scope-guarded Trợ lý AI Kho (Smart WH) grounded in real DB & demand forecasts.

Formatting and operational rules are defined in SYSTEM_PROMPT.md.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from app.ml.forecaster import forecast_series, load_model_bundle
from app.services.receipt_ocr import analyze_receipt_images, format_timestamp_vn
from app.services.wms_repository import WmsRepository

SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent / "SYSTEM_PROMPT.md"


def get_system_prompt() -> str:
    """Load the persisted system instruction & formatting rules for Trợ lý AI Kho."""
    if SYSTEM_PROMPT_PATH.is_file():
        return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return "Bạn là Trợ lý AI Kho của hệ thống Smart WH."


ASSISTANT_SYSTEM_PROMPT: str = get_system_prompt()

DEFAULT_SUGGESTED_QUESTIONS: list[str] = [
    "Tổng quan tồn kho và cảnh báo rủi ro hiện tại?",
    "Top sản phẩm có nguy cơ cạn hàng cần nhập gấp?",
    "Dự báo nhu cầu mã SW-BEP-001 trong 21 ngày tới?",
    "Thống kê nhập kho và xuất kho 30 ngày gần nhất?",
]

RISK_LABEL_VI: dict[str, str] = {
    "CRITICAL_STOCKOUT": "Cạn hàng nghiêm trọng",
    "UNDERSTOCK": "Thiếu hàng",
    "OVERSTOCK": "Tồn dư thừa",
    "HEALTHY": "Ổn định",
}

WH_DOMAIN_KEYWORDS: tuple[str, ...] = (
    # Vietnamese warehouse terms (normalized without diacritics)
    "ton kho",
    "ton an toan",
    "can hang",
    "het hang",
    "thieu hang",
    "thieu hut",
    "ton dong",
    "du thua",
    "du ton",
    "thua ton",
    "ton kho cao",
    "ton kho qua cao",
    "ton cao",
    "nguy co cao ve ton kho",
    "rui ro cao ve ton kho",
    "cham luan chuyen",
    "vuot muc an toan",
    "vuot nguong an toan",
    "khong an toan",
    "nhap kho",
    "xuat kho",
    "nhap xuat",
    "phieu nhap",
    "phieu xuat",
    "du bao",
    "nhu cau",
    "canh bao",
    "rui ro",
    "bo sung",
    "nhap hang",
    "nhap gap",
    "dat hang",
    "kiem ke",
    "san pham",
    "ma hang",
    "so du",
    "kho hang",
    "trong kho",
    "nha cung cap",
    "dai ly",
    "mo hinh",
    "huan luyen",
    "chinh sach ton",
    "ngay ton",
    "so luong san pham",
    "hien co trong kho",
    "ton kho thap",
    "ton thap",
    "sap het",
    # High-demand / consumption / replenishment phrasing
    "ban chay",
    "ban cao",
    "tieu thu",
    "tieu thu nhieu",
    "tieu thu cao",
    "suc tieu thu",
    "nhu cau cao",
    "nhu cau ban",
    "nhu cau nhap",
    "nhu cau nhap cao",
    "xuat nhieu",
    "xuat cao",
    "luong xuat",
    "goi y nhap",
    "nguy co ton",
    "nguy co",
    "can chu y",
    "chu y",
    "can luu y",
    "dang chu y",
    "can quan tam",
    "uu tien",
    "danh sach san pham",
    "top san pham",
    # Action recommendation / replenishment advice phrasing
    "de xuat",
    "goi y xu ly",
    "xu ly the nao",
    "xu ly sao",
    "nen nhap",
    "nhap bao nhieu",
    "phuong an xu ly",
    "hanh dong",
    "dieu chuyen",
    "ngung nhap",
    # Operational report phrasing
    "bao cao",
    "lap bao cao",
    "bao cao tu dong",
    "tao bao cao",
    "tong hop bao cao",
    "report",
    # English / system keywords
    "smart wh",
    "wh",
    "wms",
    "sstorage",
    "sku",
    "warehouse",
    "inventory",
    "stock",
    "stockout",
    "understock",
    "overstock",
    "safety stock",
    "reorder",
    "replenish",
    "days of supply",
    "dos",
    "inbound",
    "outbound",
    "forecast",
    "demand",
    "alert",
    "lead time",
    "lightgbm",
    "xgboost",
    "mae",
    "rmse",
    "mape",
    "wmape",
    "etl",
)

OUT_OF_SCOPE_KEYWORDS: tuple[str, ...] = (
    "thoi tiet",
    "weather",
    "bong da",
    "football",
    "world cup",
    "chinh tri",
    "politics",
    "bau cu",
    "nau an",
    "mon an",
    "recipe",
    "du lich",
    "travel",
    "phim",
    "movie",
    "nhac",
    "bai hat",
    "chung khoan",
    "bitcoin",
    "crypto",
    "gia vang",
    "tinh yeu",
    "tu vi",
    "xo so",
    "viet tho",
    "ke chuyen cuoi",
    "joke",
    "leetcode",
    "javascript",
    "html",
    "css",
    "thu do",
    "tong thong",
    "lich su the gioi",
    "suc khoe",
    "chua benh",
)

GREETING_PATTERNS: tuple[str, ...] = (
    "xin chao",
    "chao ban",
    "chao em",
    "chao ad",
    "chao ai",
    "chao bot",
    "chao buoi sang",
    "chao buoi chieu",
    "chao buoi toi",
    "chao",
    "alo",
    "hello",
    "hi",
    "hey",
    "ban la ai",
    "ban lam duoc gi",
    "huong dan",
    "help",
)

# Canonical vocabulary for Vietnamese Telex / typo-tolerant intent understanding
_CANONICAL_TYPO_VOCAB: tuple[str, ...] = (
    # Greetings & help
    "xin",
    "chao",
    "hello",
    "huong",
    "dan",
    # Core warehouse, inventory & forecasting terms
    "ton",
    "kho",
    "san",
    "pham",
    "hang",
    "nhap",
    "xuat",
    "bao",
    "cao",
    "nhu",
    "cau",
    "canh",
    "rui",
    "nguy",
    "can",
    "het",
    "thieu",
    "hut",
    "thua",
    "dong",
    "cham",
    "luan",
    "chuyen",
    "toan",
    "vuot",
    "muc",
    "nguong",
    "chay",
    "tieu",
    "nhieu",
    "thap",
    "nhat",
    "goi",
    "ngung",
    "dieu",
    "sung",
    "gap",
    "lap",
    "tong",
    "quan",
    "hop",
    "danh",
    "sach",
    "luong",
    "hien",
    "ngay",
    "tuan",
    "thang",
    "kiem",
    "tra",
    "quet",
    "anh",
    "hoa",
    "don",
    "bien",
    "lai",
    "dau",
    "tien",
    "cuoi",
    "cung",
    "bat",
    "ngau",
    "nhien",
    "nho",
    "tom",
    "tat",
    "chu",
    "khong",
    "chi",
    "tiet",
    "truoc",
    "sau",
    "giao",
    "dich",
    "phieu",
    "cung",
    "cap",
    "forecast",
    "report",
    "stock",
    "stockout",
    "understock",
    "overstock",
    "warehouse",
    "inventory",
    "alert",
    "random",
)
_CANONICAL_TYPO_SET: frozenset[str] = frozenset(_CANONICAL_TYPO_VOCAB)

# Direct compound/common typo replacements before token-level fuzzy normalization
_DIRECT_TYPO_REPLACEMENTS: dict[str, str] = {
    "xinchao": "xin chao",
    "chaoban": "chao ban",
    "tonkho": "ton kho",
    "baocao": "bao cao",
    "canhbao": "canh bao",
    "dubao": "du bao",
    "hethang": "het hang",
    "thieuhang": "thieu hang",
    "canhang": "can hang",
    "nhapkho": "nhap kho",
    "xuatkho": "xuat kho",
    "sanpham": "san pham",
    "ophamar": "pham",
    "phamar": "pham",
    "phamr": "pham",
    "banchay": "ban chay",
    "dexuat": "de xuat",
    "nhucau": "nhu cau",
    "kiemtra": "kiem tra",
    "tongquan": "tong quan",
    "ruiro": "rui ro",
    "nguyco": "nguy co",
    "huongdan": "huong dan",
    "hiii": "hi",
    "hii": "hi",
    "helo": "hello",
    "helllo": "hello",
    "heloo": "hello",
    "duwj": "du",
    "duw": "du",
    "cwo": "co",
    "khow": "kho",
    "tonf": "ton",
    "thuw": "thu",
    "thws": "thu",
    "ngya": "ngay",
    "ngayf": "ngay",
    "hanfg": "hang",
    "hangf": "hang",
    "baos": "bao",
    "caao": "cao",
    "chajy": "chay",
    "xuaat": "xuat",
    "nhaap": "nhap",
}

# Words belonging to normal Vietnamese grammar or out-of-scope topics that must NOT be fuzzy-altered
_PROTECTED_TOKENS: frozenset[str] = frozenset(
    {
        "thoi",
        "tiet",
        "weather",
        "bong",
        "world",
        "cup",
        "chinh",
        "tri",
        "nau",
        "pho",
        "bitcoin",
        "crypto",
        "vang",
        "phim",
        "nhac",
        "javascript",
        "python",
        "java",
        "html",
        "css",
        "cuoi",
        "chuyen",
        "lich",
        "tho",
        "tuvi",
        "xoso",
        "suc",
        "khoe",
        "benh",
        "noi",
        "hom",
        "nay",
        "the",
        "nao",
        "ngon",
        "mon",
        "cach",
        "viet",
        "code",
        "mang",
        "sap",
        "xep",
        "gia",
        "mot",
        "truyen",
        "dich",
        "hay",
        "toi",
        "ban",
        "cua",
        "duoc",
        "cho",
        "xem",
        "trong",
        "nhung",
        "cac",
        "kia",
        "sao",
        "vai",
        "con",
        "tren",
        "duoi",
        "nua",
        "nay",
        "gio",
        "vua",
        "roi",
        "luc",
        "nay",
        "dang",
        "nha",
        "qua",
        "rat",
        "het",
        "cung",
        "voi",
        "neu",
        "thi",
        "nhe",
        "nha",
        "thu",
        "may",
        "lam",
        "giup",
    }
)


def _damerau_levenshtein(a: str, b: str) -> int:
    """Fast Damerau-Levenshtein distance (supports insertions, deletions, substitutions, and adjacent transpositions)."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            val = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, d[i - 2][j - 2] + 1)
            d[i][j] = val
    return d[la][lb]


def _telex_skeleton(token: str) -> str:
    """Strip common Vietnamese Telex misfire artifacts (e.g. 'chhafo' -> 'chao', 'tonf' -> 'ton', 'hanfg' -> 'hang')."""
    # 1. Collapse repeated adjacent letters (chhafo -> chafo, caao -> cao, nhieeu -> nhieu)
    s = re.sub(r"([a-z])\1+", r"\1", token)
    # 2. Strip Telex tone/horn letters typed after a vowel (af->a, of->o, aw->a, ow->o, uw->u, etc.)
    s = re.sub(r"([aeiouy])[fsrxjw]+", r"\1", s)
    # 3. Strip trailing stray Telex tone key after Vietnamese consonant coda (hanfg -> hang, tonf -> ton, sanr -> san)
    s = re.sub(r"(ng|nh|ch|[mnptc])[fsrxjw]+$", r"\1", s)
    s = re.sub(r"([aeiouy])([fsrxjw])([mnptcgnh]+)$", r"\1\3", s)
    # 4. Collapse again in case stripping created adjacent duplicates
    s = re.sub(r"([a-z])\1+", r"\1", s)
    return s


def _correct_typo_token(token: str) -> str:
    if not token or not token.isalpha():
        return token
    if token in _DIRECT_TYPO_REPLACEMENTS:
        return _DIRECT_TYPO_REPLACEMENTS[token]
    if token in _CANONICAL_TYPO_SET or token in _PROTECTED_TOKENS:
        return token
    if len(token) < 3:
        return token

    # Step 1: Exact match after Telex-skeleton cleanup (e.g. 'chhafo' -> 'chao', 'sanr' -> 'san', 'canhj' -> 'canh')
    skel = _telex_skeleton(token)
    if skel in _DIRECT_TYPO_REPLACEMENTS:
        return _DIRECT_TYPO_REPLACEMENTS[skel]
    if skel in _CANONICAL_TYPO_SET and skel not in _PROTECTED_TOKENS:
        return skel

    # Step 2: Fuzzy Damerau-Levenshtein match for tokens length >= 4 (transpositions / 1-2 char typos)
    probe = skel if len(skel) >= 4 else token
    if len(probe) < 4:
        return token

    max_dist = 1 if len(probe) <= 5 else 2
    best_word: str | None = None
    best_dist = max_dist + 1

    for cand in _CANONICAL_TYPO_VOCAB:
        if len(cand) < 4:
            continue
        if abs(len(cand) - len(probe)) > max_dist:
            continue
        # Guard against false positives: require matching starting letter or swapped first-two letters
        same_start = cand[0] == probe[0]
        swapped_start = len(cand) >= 2 and len(probe) >= 2 and cand[0] == probe[1] and cand[1] == probe[0]
        if not (same_start or swapped_start):
            continue
        dist = _damerau_levenshtein(probe, cand)
        if dist < best_dist:
            best_dist = dist
            best_word = cand
            if dist == 1:
                break

    if best_word is not None and best_dist <= max_dist:
        return best_word
    return token


def _correct_vietnamese_typos(norm_text: str) -> str:
    if not norm_text:
        return norm_text
    corrected_parts: list[str] = []
    for raw_tok in norm_text.split(" "):
        if not raw_tok:
            continue
        # Separate leading/trailing punctuation while keeping SKU tokens intact
        m = re.match(r"^([^a-z0-9]*)([a-z0-9_-]+)([^a-z0-9]*)$", raw_tok)
        if not m:
            corrected_parts.append(raw_tok)
            continue
        lead, core, trail = m.groups()
        fixed = _correct_typo_token(core)
        corrected_parts.append(f"{lead}{fixed}{trail}")
    return re.sub(r"\s+", " ", " ".join(corrected_parts)).strip()

SKU_REGEX = re.compile(
    r"\b([A-Z]{2,6}-[A-Z0-9]{1,8}(?:-[A-Z0-9]{1,8}){1,2}|P\d{4}|(?:FOODS|HOBBIES|HOUSEHOLD)_\d+_\d+|FAV_\d+|[A-Z]{2,6}-\d{2,6}|[A-Z]{2,5}\d{3,6})\b",
    re.IGNORECASE,
)
WAREHOUSE_REGEX = re.compile(
    r"\b(MAIN_WMS|S\d{3}|(?:CA|TX|WI)_\d+|FAV_STORE_\d+)\b",
    re.IGNORECASE,
)


def _fmt_int(value: float | int | None) -> str:
    if value is None:
        return "—"
    return f"{round(float(value)):,}"


def _fmt_dec(value: float | int | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):,.{digits}f}"


def _risk_vi(level: str | None) -> str:
    return RISK_LABEL_VI.get(str(level or "").upper(), str(level or "—"))


def _wh_label(warehouse_id: str | None) -> str:
    if not warehouse_id:
        return "—"
    return "Kho chính" if str(warehouse_id).upper() == "MAIN_WMS" else str(warehouse_id)


def _action_text(risk_level: str | None, order_qty: float) -> str:
    lvl = str(risk_level or "").upper()
    if lvl == "CRITICAL_STOCKOUT":
        qty = max(order_qty, 0.0)
        return f"Nhập khẩn cấp **+{_fmt_int(qty)}**" if qty > 0 else "Kiểm tra nhập khẩn cấp"
    if lvl == "UNDERSTOCK":
        qty = max(order_qty, 0.0)
        return f"Nhập bổ sung **+{_fmt_int(qty)}**" if qty > 0 else "Theo dõi bổ sung"
    if lvl == "OVERSTOCK":
        return "Tạm ngừng nhập (0) · Đẩy xuất / điều chuyển"
    return "Duy trì theo dõi (0)"


def _to_context_skus(items: list[dict[str, Any]], max_items: int | None = None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for it in items:
        sku = str(it.get("sku_id") or it.get("sku") or "").strip()
        wh = str(it.get("warehouse_id") or "MAIN_WMS").strip()
        if not sku:
            continue
        pair = (sku, wh)
        if pair not in seen:
            seen.add(pair)
            out.append({"sku_id": sku, "warehouse_id": wh})
        if max_items is not None and len(out) >= max_items:
            break
    return out


def _references_previous_context(normalized_msg: str) -> bool:
    return _contains_any_phrase(
        normalized_msg,
        (
            "san pham tren",
            "ma tren",
            "sku tren",
            "danh sach tren",
            "nhom tren",
            "vua roi",
            "vua liet ke",
            "vua neu",
            "o tren",
            "phia tren",
            "danh sach nay",
            "nhom nay",
            "cac ma nay",
            "cac san pham nay",
            "nhung san pham nay",
            "nhung ma nay",
            "cac san pham do",
            "nhung san pham do",
            "cho chung",
        ),
    )


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    nfkd = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    stripped = stripped.replace("đ", "d")
    compact = re.sub(r"\s+", " ", stripped)
    return _correct_vietnamese_typos(compact)


def extract_horizon_days(normalized_msg: str, default_days: int = 14) -> int:
    m_days = re.search(r"\b(\d{1,3})\s*(?:ngay|day|days)\b", normalized_msg)
    if m_days:
        return max(1, min(365, int(m_days.group(1))))

    m_weeks = re.search(r"\b(\d{1,2})\s*(?:tuan|week|weeks)\b", normalized_msg)
    if m_weeks:
        return max(1, min(365, int(m_weeks.group(1)) * 7))

    m_months = re.search(r"\b(\d{1,2})\s*(?:thang|month|months)\b", normalized_msg)
    if m_months:
        return max(1, min(365, int(m_months.group(1)) * 30))

    return default_days


DEFAULT_LIST_LIMIT = 10


def extract_explicit_limit(normalized_msg: str, max_limit: int | None = None) -> int | None:
    """Return user-requested item count if explicitly stated, else None (never confuses with time horizons)."""
    patterns = (
        r"\btop\s+(\d{1,5})\b",
        r"\b(\d{1,5})\s*(?:nhom san pham|nhom hang|nhom|san pham|sp|ma hang|ma sku|ma|sku|mat hang|hang hoa|hang|canh bao|rui ro|de xuat|chuoi|dong|item|items|products|alerts|alert)\b",
        r"\b(?:cho toi|cho minh|cho|chon|lay|liet ke|xem|hien thi|hien|tra ve|xuat|danh sach|goi y|tim)\s+(\d{1,5})\b(?!\s*(?:ngay|tuan|thang|nam|day|days|week|weeks|month|months))",
    )
    for pat in patterns:
        match = re.search(pat, normalized_msg)
        if match:
            val = max(1, int(match.group(1)))
            return min(max_limit, val) if max_limit is not None else val
    return None


def extract_limit(
    normalized_msg: str,
    default_limit: int = DEFAULT_LIST_LIMIT,
    max_limit: int | None = None,
) -> int:
    """Extract requested item count (e.g. '19 canh bao', '50 san pham', 'top 15'); defaults to 10 when omitted."""
    explicit = extract_explicit_limit(normalized_msg, max_limit=max_limit)
    return explicit if explicit is not None else default_limit


def extract_is_random(normalized_msg: str) -> bool:
    return _contains_any_phrase(
        normalized_msg,
        (
            "bat ky",
            "ngau nhien",
            "chon dai",
            "lay dai",
            "random",
            "vi du vai",
            "tu chon",
        ),
    )


def extract_entities(raw_msg: str) -> tuple[str | None, str | None]:
    sku_match = SKU_REGEX.search(raw_msg)
    wh_match = WAREHOUSE_REGEX.search(raw_msg)
    sku = sku_match.group(1).upper() if sku_match else None
    wh = wh_match.group(1).upper() if wh_match else None
    return sku, wh


def _contains_any_phrase(norm_text: str, phrases: tuple[str, ...]) -> bool:
    for phrase in phrases:
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", norm_text):
            return True
    return False


def classify_scope_and_intent(raw_msg: str) -> tuple[bool, str]:
    norm = normalize_text(raw_msg)
    sku, wh = extract_entities(raw_msg)

    has_wh_keyword = _contains_any_phrase(norm, WH_DOMAIN_KEYWORDS)
    has_wh_entity = bool(sku or wh)
    has_out_of_scope = _contains_any_phrase(norm, OUT_OF_SCOPE_KEYWORDS)

    if not has_wh_keyword and not has_wh_entity and not has_out_of_scope:
        if _contains_any_phrase(norm, GREETING_PATTERNS):
            return True, "GREETING_HELP"
        return False, "OUT_OF_SCOPE"

    if has_out_of_scope and not (has_wh_keyword or has_wh_entity):
        return False, "OUT_OF_SCOPE"

    if not (has_wh_keyword or has_wh_entity):
        return False, "OUT_OF_SCOPE"

    if _contains_any_phrase(norm, ("lightgbm", "xgboost", "mae", "rmse", "mape", "wmape", "mo hinh", "do chinh xac")):
        return True, "MODEL_METRICS"

    # Automatic operational warehouse report inside chat (shares data source with /reports)
    has_report_signal = _contains_any_phrase(
        norm,
        (
            "lap bao cao",
            "bao cao tu dong",
            "tao bao cao",
            "tong hop bao cao",
            "xuat bao cao",
            "bao cao van hanh",
            "bao cao ton kho",
            "bao cao nhap xuat",
            "bao cao du bao",
            "bao cao kho",
            "bao cao ky",
            "bao cao",
            "report",
        ),
    )
    if has_report_signal:
        return True, "AUTO_REPORT"

    # Explicit action / replenishment recommendation queries
    has_action_signal = _contains_any_phrase(
        norm,
        (
            "de xuat",
            "goi y xu ly",
            "xu ly the nao",
            "xu ly sao",
            "nen nhap",
            "nhap bao nhieu",
            "phuong an xu ly",
            "nen lam gi",
            "goi y nhap",
        ),
    )

    if has_action_signal and not _contains_any_phrase(norm, ("du bao", "forecast")):
        return True, "ACTION_RECOMMENDATION"

    # Risk / stockout / overstock / reorder / high replenishment need queries
    has_risk_signal = _contains_any_phrase(
        norm,
        (
            "canh bao",
            "rui ro",
            "nguy co",
            "nguy co ton",
            "nguy co ton kho cao",
            "nguy co cao ve ton kho",
            "nguy co cao ve ton",
            "rui ro cao ve ton kho",
            "rui ro cao ve ton",
            "can hang",
            "stockout",
            "understock",
            "overstock",
            "thieu hang",
            "thieu hut",
            "du thua",
            "du ton",
            "thua ton",
            "ton dong",
            "ton kho cao",
            "ton kho qua cao",
            "ton cao",
            "cham luan chuyen",
            "vuot muc",
            "vuot muc an toan",
            "vuot nguong an toan",
            "khong an toan",
            "bo sung",
            "nhap gap",
            "nhu cau nhap",
            "nhu cau nhap cao",
            "goi y nhap",
            "days of supply",
            "ton an toan",
            "safety stock",
            "reorder",
            "can chu y",
            "chu y",
            "can luu y",
            "dang chu y",
            "can quan tam",
            "uu tien",
        ),
    )

    # High-demand / best-seller / consumption list queries (without a single specific SKU)
    has_high_demand_signal = _contains_any_phrase(
        norm,
        (
            "ban chay",
            "ban cao",
            "nhu cau cao",
            "nhu cau ban",
            "tieu thu nhieu",
            "tieu thu cao",
            "suc tieu thu",
            "xuat nhieu",
            "xuat cao",
        ),
    )

    # Specific low-stock / out-of-stock / warehouse inventory count queries -> STOCK_LOOKUP
    has_low_or_oos_signal = _contains_any_phrase(
        norm,
        ("het hang", "ton kho thap", "ton thap", "ton kho it", "ton it", "sap het"),
    )
    has_inventory_count_signal = _contains_any_phrase(
        norm,
        ("so luong san pham", "hien co trong kho", "co bao nhieu san pham", "danh sach san pham trong kho", "danh sach ton kho"),
    )

    if has_low_or_oos_signal and not _contains_any_phrase(norm, ("canh bao", "nguy co", "rui ro", "du bao")):
        return True, "STOCK_LOOKUP"

    if has_inventory_count_signal and not (has_risk_signal or has_high_demand_signal):
        return True, "STOCK_LOOKUP"

    if has_risk_signal and not (sku and _contains_any_phrase(norm, ("du bao", "forecast"))):
        return True, "RISK_ALERTS"

    if has_high_demand_signal and not sku:
        return True, "HIGH_DEMAND_LIST"

    if _contains_any_phrase(norm, ("du bao", "forecast", "nhu cau")) and (
        sku or _contains_any_phrase(norm, ("ngay", "tuan", "thang", "day", "days", "week", "month"))
    ):
        # If asking for a list of multiple SKUs (e.g., "danh sach 20 san pham du bao nhu cau cao")
        if not sku and _contains_any_phrase(norm, ("danh sach", "top", "nhieu", "cao", "bat ky", "ngau nhien")):
            return True, "HIGH_DEMAND_LIST"
        return True, "SKU_FORECAST"

    if _contains_any_phrase(
        norm,
        ("nhap kho", "xuat kho", "nhap xuat", "giao dich", "inbound", "outbound", "phieu nhap", "phieu xuat"),
    ):
        return True, "INBOUND_OUTBOUND"

    if sku or _contains_any_phrase(norm, ("het hang", "ton kho", "so du", "san pham", "ton hien tai")):
        return True, "STOCK_LOOKUP"

    return True, "WH_OVERVIEW"


_VI_WORD_ORDINALS: dict[str, int] = {
    "thu nhat": 1,
    "dau tien": 1,
    "thu hai": 2,
    "thu ba": 3,
    "thu tu": 4,
    "thu bon": 4,
    "thu nam": 5,
    "thu sau": 6,
    "thu bay": 7,
    "thu tam": 8,
    "thu chin": 9,
    "thu muoi": 10,
}


def _extract_requested_ordinal(norm: str, total_len: int) -> int | None:
    """Return 1-based ordinal position requested by user (e.g. 'sản phẩm thứ 3' -> 3, 'con thứ 7' -> 7)."""
    if total_len <= 0:
        return None
    if _contains_any_phrase(norm, ("cuoi cung", "ma cuoi", "san pham cuoi", "con cuoi", "muc cuoi")):
        return total_len
    m = re.search(r"\b(?:thu|so|dong|hang|vi tri|muc)\s*(\d{1,3})\b", norm)
    if m:
        return int(m.group(1))
    for phrase, pos in _VI_WORD_ORDINALS.items():
        if _contains_any_phrase(norm, (phrase,)):
            return pos
    return None


def _extract_ordinal_index(norm: str, total_len: int) -> int | None:
    pos = _extract_requested_ordinal(norm, total_len)
    if pos is not None and 1 <= pos <= total_len:
        return pos - 1
    return None


def _has_explicit_horizon(norm: str) -> bool:
    return bool(re.search(r"\b\d{1,3}\s*(?:ngay|tuan|thang|day|days|week|weeks|month|months)\b", norm))


def _is_memory_summary_query(norm: str) -> bool:
    return _contains_any_phrase(
        norm,
        (
            "tom tat cuoc tro chuyen",
            "tom tat lai",
            "nay gio",
            "da kiem tra nhung ma nao",
            "da xem nhung ma nao",
            "ban dang nho",
            "ban con nho",
            "nho nhung gi",
            "bo nho",
        ),
    )


def _is_single_sku_pronoun(norm: str) -> bool:
    return _contains_any_phrase(
        norm,
        (
            "ma do",
            "san pham do",
            "ma nay",
            "san pham nay",
            "ma vua roi",
            "san pham vua roi",
            "ma vua xem",
            "con 7 ngay",
            "con 14 ngay",
            "con 21 ngay",
            "con 30 ngay",
            "con 60 ngay",
            "thi sao",
            "doi sang",
        ),
    )


class SmartWmsAssistant:
    """Grounded internal Trợ lý AI Kho restricted strictly to Smart WH operations."""

    system_prompt: str = ASSISTANT_SYSTEM_PROMPT

    def __init__(self, repo: WmsRepository, artifacts_dir: Path):
        self.repo = repo
        self.artifacts_dir = artifacts_dir
        self._product_names_cache: dict[str, str] | None = None

    def _get_product_names_map(self) -> dict[str, str]:
        if self._product_names_cache is None:
            self._product_names_cache = (
                self.repo.get_product_names_map()
                if hasattr(self.repo, "get_product_names_map")
                else {}
            )
        return self._product_names_cache

    def _product_name_for_sku(self, sku: str | None, fallback: str | None = None) -> str:
        if not sku:
            return fallback or "—"
        name = self._get_product_names_map().get(str(sku).strip().upper())
        if name:
            return name
        return fallback or "—"

    def _sku_with_name(self, sku: str, explicit_name: str | None = None) -> str:
        name = (explicit_name or "").strip() or self._get_product_names_map().get(str(sku).strip().upper(), "")
        if name and name.upper() != str(sku).strip().upper():
            return f"**{sku}** ({name})"
        return f"**{sku}**"

    def _build_listed_items(self, raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Build 1-based ordered list records enriched with real product names for exact ordinal grounding."""
        if not raw_items:
            return []
        name_map = self._get_product_names_map()
        out: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for it in raw_items:
            sku = str(it.get("sku_id") or it.get("sku") or "").strip()
            if not sku:
                continue
            wh = str(it.get("warehouse_id") or "MAIN_WMS").strip()
            pair = (sku.upper(), wh.upper())
            if pair in seen:
                continue
            seen.add(pair)
            prod_name = (
                str(it.get("product_name") or it.get("name") or "").strip()
                or name_map.get(sku.upper())
                or sku
            )
            cur_stock = it.get("current_stock")
            if cur_stock is None:
                cur_stock = it.get("quantity_on_hand")
            out.append(
                {
                    "position": len(out) + 1,
                    "sku_id": sku,
                    "product_name": prod_name,
                    "warehouse_id": wh,
                    "current_stock": float(cur_stock) if cur_stock is not None else None,
                    "total_forecast_demand": (
                        float(it["total_forecast_demand"])
                        if it.get("total_forecast_demand") is not None
                        else None
                    ),
                    "horizon_days": int(it["horizon_days"]) if it.get("horizon_days") is not None else 14,
                    "days_of_supply": (
                        float(it["days_of_supply"]) if it.get("days_of_supply") is not None else None
                    ),
                    "safety_stock": (
                        float(it["safety_stock"]) if it.get("safety_stock") is not None else None
                    ),
                    "risk_level": str(it["risk_level"]) if it.get("risk_level") else None,
                    "recommended_order_qty": (
                        float(it["recommended_order_qty"])
                        if it.get("recommended_order_qty") is not None
                        else 0.0
                    ),
                }
            )
        return out

    def _finalize_with_memory(
        self,
        response: dict[str, Any],
        prev_memory: dict[str, Any],
        *,
        sku: str | None = None,
        warehouse_id: str | None = None,
        horizon_days: int | None = None,
        prev_listed_items: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        checked: list[str] = list(prev_memory.get("checked_skus") or [])
        listed = response.get("last_listed_skus") or []

        # Derive 1-based listed_items from response if not explicitly set
        if "listed_items" not in response or not response.get("listed_items"):
            sd = response.get("structured_data")
            extracted_raw: list[dict[str, Any]] = []
            if isinstance(sd, dict):
                if isinstance(sd.get("items"), list) and sd["items"]:
                    extracted_raw = sd["items"]
                elif isinstance(sd.get("ml_alerts"), dict) and isinstance(sd["ml_alerts"].get("items"), list):
                    extracted_raw = sd["ml_alerts"]["items"]
            if extracted_raw:
                response["listed_items"] = self._build_listed_items(extracted_raw)
            elif prev_listed_items:
                response["listed_items"] = list(prev_listed_items)
            elif listed:
                response["listed_items"] = self._build_listed_items(listed)
            else:
                response["listed_items"] = []

        next_sku = sku or prev_memory.get("last_sku")
        next_wh = warehouse_id or prev_memory.get("last_warehouse")
        if sku:
            if sku not in checked:
                checked.append(sku)
        elif len(listed) == 1 and listed[0].get("sku_id"):
            next_sku = listed[0]["sku_id"]
            next_wh = listed[0].get("warehouse_id") or next_wh
            if next_sku not in checked:
                checked.append(next_sku)
        elif listed:
            for item in listed[:5]:
                sid = item.get("sku_id")
                if sid and sid not in checked:
                    checked.append(sid)

        sd = response.get("structured_data")
        next_branch = (
            sd.get("alert_branch")
            if isinstance(sd, dict) and sd.get("alert_branch")
            else prev_memory.get("last_alert_branch")
        )
        next_horizon = (
            sd.get("horizon_days")
            if isinstance(sd, dict) and sd.get("horizon_days")
            else (horizon_days if horizon_days else prev_memory.get("last_horizon_days"))
        )

        response["memory"] = {
            "last_sku": next_sku,
            "last_warehouse": next_wh,
            "last_horizon_days": next_horizon,
            "last_intent": response.get("intent") or prev_memory.get("last_intent"),
            "last_alert_branch": next_branch,
            "checked_skus": checked[-40:],
            "last_listed_items": response.get("listed_items") or prev_memory.get("last_listed_items") or [],
            "turn_count": int(prev_memory.get("turn_count") or 0) + 1,
        }
        return response

    def answer(
        self,
        message: str,
        default_horizon_days: int = 14,
        context_skus: list[dict[str, str]] | None = None,
        history: list[dict[str, Any]] | None = None,
        memory: dict[str, Any] | None = None,
        images: list[dict[str, Any]] | None = None,
        scanned_code: str | None = None,
        listed_items: list[dict[str, Any]] | None = None,
        user_memories: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        prev_context = context_skus or []
        prev_memory = dict(memory or {})
        active_user_memories = user_memories or []
        attachments = images or []
        raw_msg = (message or "").strip()
        norm = normalize_text(raw_msg)
        sku, wh = extract_entities(raw_msg)
        if sku is None and raw_msg:
            name_map = self._get_product_names_map()
            if name_map:
                for tok in re.findall(r"[A-Za-z0-9_-]{3,40}", raw_msg):
                    cand = tok.upper()
                    if cand in name_map:
                        sku = cand
                        break
        has_horizon = _has_explicit_horizon(norm)

        # Pull preferred horizon from session memory or active user memories
        user_pref_horizon = None
        for um in active_user_memories:
            if um.get("memory_key") == "preferred_horizon_days":
                try:
                    user_pref_horizon = int(um["memory_value"])
                except Exception:
                    pass
        mem_horizon = int(prev_memory.get("last_horizon_days") or user_pref_horizon or default_horizon_days)
        horizon_days = extract_horizon_days(norm, default_days=mem_horizon if not has_horizon else default_horizon_days)
        explicit_limit = extract_explicit_limit(norm)
        requested_limit = explicit_limit if explicit_limit is not None else DEFAULT_LIST_LIMIT
        is_random = extract_is_random(norm)

        # Resolve active 1-based ordered list from DB turn history / memory / context_skus
        prev_listed_items: list[dict[str, Any]] = list(
            listed_items
            or prev_memory.get("last_listed_items")
            or (self._build_listed_items(prev_context) if prev_context else [])
        )
        if not prev_context and prev_listed_items:
            prev_context = [
                {"sku_id": it["sku_id"], "warehouse_id": it.get("warehouse_id", "MAIN_WMS")}
                for it in prev_listed_items
                if it.get("sku_id")
            ]

        # 0. Direct camera scan workflow (QR / Barcode / SKU from Camera Scanner)
        if scanned_code:
            res = self._handle_scanned_product(
                scanned_code=scanned_code,
                warehouse_id=wh,
                prev_context=prev_context,
            )
            scan_sku = res.pop("_resolved_sku", None)
            return self._finalize_with_memory(
                res, prev_memory, sku=scan_sku or sku, warehouse_id=wh, horizon_days=horizon_days, prev_listed_items=prev_listed_items
            )

        # 1. Image attachment workflow (receipt/invoice/order OCR & label analysis)
        if attachments:
            res = self._handle_image_lookup(
                raw_msg=raw_msg,
                norm=norm,
                sku=sku,
                warehouse_id=wh,
                horizon_days=horizon_days,
                images=attachments,
                prev_context=prev_context,
            )
            img_sku = res.pop("_resolved_sku", None)
            return self._finalize_with_memory(
                res, prev_memory, sku=img_sku or sku, warehouse_id=wh, horizon_days=horizon_days, prev_listed_items=prev_listed_items
            )

        # 2. Conversation memory recall / thread summary
        if _is_memory_summary_query(norm):
            res = self._handle_memory_summary(
                prev_memory=prev_memory,
                prev_context=prev_context,
                history=history or [],
                user_memories=active_user_memories,
            )
            return self._finalize_with_memory(res, prev_memory, horizon_days=horizon_days, prev_listed_items=prev_listed_items)

        # 3. STRICT 1-based ordinal grounding against the latest list in this thread
        if not sku and prev_listed_items:
            ord_pos = _extract_requested_ordinal(norm, len(prev_listed_items))
            if ord_pos is not None:
                if ord_pos < 1 or ord_pos > len(prev_listed_items):
                    res = self._handle_ordinal_out_of_bounds(
                        requested_pos=ord_pos,
                        listed_items=prev_listed_items,
                        prev_context=prev_context,
                    )
                    return self._finalize_with_memory(
                        res, prev_memory, horizon_days=horizon_days, prev_listed_items=prev_listed_items
                    )
                res = self._handle_ordinal_item_detail(
                    pos=ord_pos,
                    listed_items=prev_listed_items,
                    norm=norm,
                    has_horizon=has_horizon,
                    horizon_days=horizon_days,
                    prev_context=prev_context,
                )
                target_sku = prev_listed_items[ord_pos - 1]["sku_id"]
                target_wh = prev_listed_items[ord_pos - 1].get("warehouse_id")
                return self._finalize_with_memory(
                    res,
                    prev_memory,
                    sku=target_sku,
                    warehouse_id=target_wh,
                    horizon_days=horizon_days,
                    prev_listed_items=prev_listed_items,
                )

        # 4. Resolve horizon-only / single-SKU pronoun follow-ups ("còn 30 ngày thì sao?", "dự báo mã đó 21 ngày")
        remembered_sku = prev_memory.get("last_sku") or (prev_context[0].get("sku_id") if prev_context else None)
        remembered_wh = prev_memory.get("last_warehouse") or (prev_context[0].get("warehouse_id") if prev_context else None)

        in_scope, intent = classify_scope_and_intent(raw_msg)

        if not sku and remembered_sku and (
            (has_horizon and (_is_single_sku_pronoun(norm) or not in_scope or intent == "WH_OVERVIEW" or intent == "SKU_FORECAST"))
            or (_is_single_sku_pronoun(norm) and not _references_previous_context(norm))
        ):
            sku = str(remembered_sku)
            wh = wh or (str(remembered_wh) if remembered_wh else None)
            in_scope = True
            if has_horizon or _contains_any_phrase(norm, ("du bao", "forecast", "nhu cau")):
                intent = "SKU_FORECAST"
            elif _contains_any_phrase(norm, ("de xuat", "nhap", "xu ly")):
                intent = "ACTION_RECOMMENDATION"
            else:
                intent = "STOCK_LOOKUP"

        # 5. Allow contextual follow-ups referencing previously listed SKUs even if short (e.g. "đề xuất cho 10 sản phẩm trên")
        if not in_scope and prev_context and _references_previous_context(norm):
            in_scope = True
            intent = "ACTION_RECOMMENDATION" if not sku else "STOCK_LOOKUP"

        if not in_scope:
            return self._finalize_with_memory(
                {
                    "reply": (
                        "Xin lỗi, tôi là Trợ lý AI Kho của hệ thống Smart WH nên chỉ hỗ trợ các câu hỏi về "
                        "tồn kho, nhập/xuất kho, dự báo nhu cầu và cảnh báo rủi ro tồn kho.\n\n"
                        "Bạn có thể chọn câu hỏi gợi ý bên dưới, gửi ảnh mã vạch/QR hoặc nhập mã SKU cần kiểm tra."
                    ),
                    "in_scope": False,
                    "intent": "OUT_OF_SCOPE",
                    "data_sources": [],
                    "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
                    "last_listed_skus": prev_context,
                    "structured_data": None,
                },
                prev_memory,
            )

        if intent == "GREETING_HELP":
            return self._finalize_with_memory(
                {
                    "reply": (
                        "Xin chào! Tôi là Trợ lý AI Kho (Smart WH), kết nối trực tiếp dữ liệu tồn kho và dự báo nhu cầu.\n"
                        "- Tra cứu tồn kho hiện tại, mã hết hàng hoặc tồn thấp.\n"
                        "- Dự báo nhu cầu xuất kho theo mã SKU và số ngày tùy chọn (7, 14, 21, 30, 60 ngày).\n"
                        "- Tổng hợp cảnh báo rủi ro (cạn hàng, thiếu hàng, tồn dư thừa) và đề xuất xử lý / nhập bổ sung.\n"
                        "- Nhận ảnh tem mã vạch / QR sản phẩm và ghi nhớ ngữ cảnh xuyên suốt cuộc trò chuyện."
                    ),
                    "in_scope": True,
                    "intent": "GREETING_HELP",
                    "data_sources": [],
                    "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
                    "last_listed_skus": prev_context,
                    "structured_data": None,
                },
                prev_memory,
            )

        if intent == "MODEL_METRICS":
            return self._finalize_with_memory(self._handle_model_metrics_redirect(prev_context), prev_memory)

        if intent == "AUTO_REPORT":
            res = self._handle_auto_report(
                warehouse_id=wh,
                horizon_days=horizon_days,
                explicit_limit=explicit_limit,
                prev_context=prev_context,
            )
            return self._finalize_with_memory(
                res,
                prev_memory,
                warehouse_id=wh,
                horizon_days=horizon_days,
                prev_listed_items=prev_listed_items,
            )

        if intent == "ACTION_RECOMMENDATION":
            res = self._handle_action_recommendation(
                norm=norm,
                sku=sku,
                warehouse_id=wh,
                explicit_limit=explicit_limit,
                randomize=is_random,
                context_skus=prev_context,
            )
            return self._finalize_with_memory(res, prev_memory, sku=sku, warehouse_id=wh, horizon_days=horizon_days)

        if intent == "SKU_FORECAST":
            res = self._handle_forecast(sku=sku, warehouse_id=wh, horizon_days=horizon_days)
            fc_data = res.get("structured_data") or {}
            return self._finalize_with_memory(
                res,
                prev_memory,
                sku=fc_data.get("sku_id") or sku,
                warehouse_id=fc_data.get("warehouse_id") or wh,
                horizon_days=horizon_days,
            )

        if intent == "HIGH_DEMAND_LIST":
            res = self._handle_high_demand_list(
                warehouse_id=wh,
                limit=requested_limit,
                explicit_limit=explicit_limit,
                randomize=is_random,
                prev_context=prev_context,
            )
            return self._finalize_with_memory(res, prev_memory, warehouse_id=wh, horizon_days=horizon_days)

        if intent == "RISK_ALERTS":
            res = self._handle_risk_alerts(
                norm=norm,
                sku=sku,
                warehouse_id=wh,
                limit=requested_limit,
                explicit_limit=explicit_limit,
                randomize=is_random,
                prev_context=prev_context,
            )
            return self._finalize_with_memory(res, prev_memory, sku=sku, warehouse_id=wh, horizon_days=horizon_days)

        if intent == "INBOUND_OUTBOUND":
            res = self._handle_inbound_outbound(sku=sku, warehouse_id=wh, prev_context=prev_context)
            return self._finalize_with_memory(res, prev_memory, sku=sku, warehouse_id=wh)

        if intent == "STOCK_LOOKUP":
            res = self._handle_stock_lookup(
                norm=norm,
                sku=sku,
                warehouse_id=wh,
                explicit_limit=explicit_limit,
                prev_context=prev_context,
            )
            return self._finalize_with_memory(res, prev_memory, sku=sku, warehouse_id=wh)

        res = self._handle_overview()
        return self._finalize_with_memory(res, prev_memory)

    def _handle_ordinal_out_of_bounds(
        self,
        *,
        requested_pos: int,
        listed_items: list[dict[str, Any]],
        prev_context: list[dict[str, str]],
    ) -> dict[str, Any]:
        total = len(listed_items)
        lines = [
            f"Danh sách gần nhất trong luồng này chỉ có **{total}** sản phẩm, không có vị trí thứ **{requested_pos}**.",
            "Bạn có thể chọn lại một trong các vị trí sau:",
        ]
        for item in listed_items[:15]:
            pos = item.get("position")
            sku = item.get("sku_id", "—")
            name = item.get("product_name") or sku
            stock_txt = f" · Tồn: {_fmt_int(item['current_stock'])}" if item.get("current_stock") is not None else ""
            lines.append(f"- {pos}. **{sku}** ({name}){stock_txt}")
        if total > 15:
            lines.append(f"- … và {total - 15} sản phẩm khác (tổng {total} mục).")

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "ORDINAL_OUT_OF_BOUNDS",
            "data_sources": ["Ngữ cảnh danh sách trong luồng"],
            "suggested_questions": [
                f"Xem sản phẩm thứ {min(total, 1)} trong danh sách trên?",
                f"Xem sản phẩm thứ {total} trong danh sách trên?",
            ],
            "listed_items": listed_items,
            "last_listed_skus": prev_context,
            "structured_data": {
                "requested_position": requested_pos,
                "available_count": total,
                "out_of_bounds": True,
            },
        }

    def _handle_ordinal_item_detail(
        self,
        *,
        pos: int,
        listed_items: list[dict[str, Any]],
        norm: str,
        has_horizon: bool,
        horizon_days: int,
        prev_context: list[dict[str, str]],
    ) -> dict[str, Any]:
        target = listed_items[pos - 1]
        sku = str(target["sku_id"])
        wh = str(target.get("warehouse_id") or "MAIN_WMS")

        # If user specifically asks to forecast this ordinal item over a horizon
        if has_horizon or _contains_any_phrase(norm, ("du bao", "forecast")):
            fc_res = self._handle_forecast(sku=sku, warehouse_id=wh, horizon_days=horizon_days)
            fc_res["reply"] = f"Vị trí **thứ {pos}** trong danh sách vừa nêu:\n{fc_res['reply']}"
            # Preserve the full list so the user can keep referencing other positions (e.g. thứ 2, thứ 5)
            fc_res["listed_items"] = listed_items
            fc_res["last_listed_skus"] = prev_context
            return fc_res

        live_prod = (
            self.repo.lookup_product_by_code_or_sku(sku)
            if hasattr(self.repo, "lookup_product_by_code_or_sku")
            else None
        )
        alerts = self.repo.list_risk_alerts(sku_id=sku, warehouse_id=wh, limit=1)
        alert_item = alerts["items"][0] if alerts.get("items") else None

        prod_name = (
            (live_prod or {}).get("name")
            or target.get("product_name")
            or sku
        )
        cur_stock = (
            live_prod["quantity_on_hand"]
            if live_prod is not None
            else (
                target["current_stock"]
                if target.get("current_stock") is not None
                else (alert_item["current_stock"] if alert_item else None)
            )
        )
        risk_lvl = (alert_item or {}).get("risk_level") or target.get("risk_level")
        fc_demand = (alert_item or {}).get("total_forecast_demand") or target.get("total_forecast_demand")
        fc_h = (alert_item or {}).get("horizon_days") or target.get("horizon_days") or 14
        dos_val = (alert_item or {}).get("days_of_supply")
        if dos_val is None:
            dos_val = target.get("days_of_supply")
        safety_val = (alert_item or {}).get("safety_stock")
        if safety_val is None:
            safety_val = target.get("safety_stock")
        order_val = float(
            (alert_item or {}).get("recommended_order_qty")
            if alert_item and alert_item.get("recommended_order_qty") is not None
            else (target.get("recommended_order_qty") or 0.0)
        )

        lines = [f"Sản phẩm ở vị trí **thứ {pos}** trong danh sách vừa nêu — **{sku}** ({prod_name})"]
        lines.append(
            f"- Kho: {_wh_label(wh)} · Tồn kho hiện tại: **{_fmt_int(cur_stock)}** đơn vị"
            + (f" · Mức rủi ro: {_risk_vi(risk_lvl)}" if risk_lvl else "")
        )
        if fc_demand is not None:
            dos_str = f"{_fmt_dec(dos_val)} ngày" if dos_val is not None else "∞"
            lines.append(
                f"- Dự báo ({fc_h}n): {_fmt_int(fc_demand)} · DoS: {dos_str} · Tồn an toàn: {_fmt_int(safety_val)}"
            )
        if risk_lvl:
            lines.append(f"- Đề xuất xử lý: {_action_text(risk_lvl, order_val)}")
        if live_prod and live_prod.get("last_inbound_at"):
            lines.append(f"- Ngày giờ nhập gần nhất: {format_timestamp_vn(live_prod['last_inbound_at'])}")

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "ORDINAL_ITEM_LOOKUP",
            "data_sources": ["Ngữ cảnh danh sách trong luồng", "Kho vận hành thực tế", "Cảnh báo rủi ro tồn kho"],
            "suggested_questions": [
                f"Dự báo nhu cầu mã {sku} trong 21 ngày tới?",
                f"Xem sản phẩm thứ {pos + 1 if pos < len(listed_items) else 1} trong danh sách trên?",
            ],
            "listed_items": listed_items,
            "last_listed_skus": prev_context,
            "structured_data": {
                "position": pos,
                "total_in_list": len(listed_items),
                "sku_id": sku,
                "product_name": prod_name,
                "warehouse_id": wh,
                "current_stock": cur_stock,
                "risk_level": risk_lvl,
                "recommended_order_qty": order_val,
            },
        }

    def _handle_memory_summary(
        self,
        *,
        prev_memory: dict[str, Any],
        prev_context: list[dict[str, str]],
        history: list[dict[str, Any]],
        user_memories: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        checked = list(prev_memory.get("checked_skus") or [])
        last_sku = prev_memory.get("last_sku")
        last_horizon = prev_memory.get("last_horizon_days") or 14
        turn_count = int(prev_memory.get("turn_count") or (len(history) // 2))

        lines = ["Tóm tắt ngữ cảnh phiên trò chuyện hiện tại (Smart WH)"]
        lines.append(f"- Số lượt trao đổi: {turn_count} · Kỳ dự báo đang áp dụng: {last_horizon} ngày")
        if last_sku:
            lines.append(f"- Mã SKU đang theo dõi gần nhất: **{last_sku}**")
        if prev_context:
            preview = ", ".join(item["sku_id"] for item in prev_context[:10])
            suffix = f" (+{len(prev_context) - 10} mã khác)" if len(prev_context) > 10 else ""
            lines.append(f"- Danh sách đang lưu trong ngữ cảnh ({len(prev_context)} SKU): {preview}{suffix}")
        if checked:
            lines.append(f"- Các mã đã tra cứu trong luồng ({len(checked)} SKU): {', '.join(checked[:12])}")
        if user_memories:
            mem_pairs = ", ".join(f"{m['memory_key']}={m['memory_value']}" for m in user_memories[:6])
            lines.append(f"- Bộ nhớ dài hạn tài khoản đang bật: {mem_pairs}")
        if not last_sku and not prev_context and not checked and not user_memories:
            lines.append("- Luồng hiện chưa có mã SKU cụ thể nào được tra cứu. Bạn có thể hỏi tồn kho, cảnh báo hoặc gửi ảnh mã SKU.")

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "MEMORY_SUMMARY",
            "data_sources": ["Ngữ cảnh phiên trò chuyện Smart WH"],
            "suggested_questions": [
                f"Đề xuất xử lý cho {len(prev_context)} sản phẩm trên?" if prev_context else "Tổng quan tồn kho và cảnh báo rủi ro hiện tại?",
                f"Dự báo nhu cầu mã {last_sku} trong 21 ngày tới?" if last_sku else "Top sản phẩm có nguy cơ cạn hàng cần nhập gấp?",
            ],
            "last_listed_skus": prev_context,
            "structured_data": {
                "turn_count": turn_count,
                "last_sku": last_sku,
                "last_horizon_days": last_horizon,
                "context_sku_count": len(prev_context),
                "checked_skus": checked,
            },
        }

    def _handle_scanned_product(
        self,
        *,
        scanned_code: str,
        warehouse_id: str | None,
        prev_context: list[dict[str, str]],
    ) -> dict[str, Any]:
        code = scanned_code.strip()
        prod = (
            self.repo.lookup_product_by_code_or_sku(code)
            if hasattr(self.repo, "lookup_product_by_code_or_sku")
            else None
        )
        if prod is None:
            matches = self.repo.search_live_product(code)
            if matches:
                m = matches[0]
                prod = {
                    "sku": str(m["sku"]),
                    "name": str(m["name"]),
                    "category": str(m.get("category") or "—"),
                    "status": str(m.get("status") or "ACTIVE"),
                    "quantity_on_hand": int(m.get("quantity_on_hand") or 0),
                    "minimum_quantity": m.get("minimum_quantity"),
                    "maximum_quantity": m.get("maximum_quantity"),
                    "safety_stock": m.get("safety_stock"),
                    "lead_time_days": m.get("lead_time_days"),
                    "matched_identifier": None,
                    "identifier_type": None,
                    "last_inbound_at": m.get("last_inbound_at"),
                    "last_inbound_qty": m.get("last_inbound_qty"),
                }

        resolved_sku = prod["sku"] if prod else code
        alerts = self.repo.list_risk_alerts(sku_id=resolved_sku, warehouse_id=warehouse_id, limit=3)
        alert_item = alerts["items"][0] if alerts.get("items") else None

        if prod is None and alert_item is None:
            return {
                "reply": (
                    f"Kết quả quét mã **{code}** (Smart WH)\n"
                    f"- Không tìm thấy sản phẩm khớp với mã `{code}` trong danh mục SMARTWH.\n"
                    "- Bạn hãy kiểm tra lại mã QR/Barcode hoặc nhập mã SKU thủ công để tra cứu."
                ).replace("`", ""),
                "in_scope": True,
                "intent": "SCAN_LOOKUP",
                "data_sources": ["Quét mã QR / Barcode", "Kho vận hành thực tế"],
                "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
                "last_listed_skus": prev_context,
                "_resolved_sku": None,
                "structured_data": {"scanned_code": code, "found": False},
            }

        status_vi = (
            "Đang hoạt động"
            if str((prod or {}).get("status", "ACTIVE")).upper() == "ACTIVE"
            else "Ngừng hoạt động"
        )
        last_in_str = format_timestamp_vn((prod or {}).get("last_inbound_at"))
        last_in_qty = (prod or {}).get("last_inbound_qty")
        if last_in_qty is not None and last_in_str != "Chưa có dữ liệu nhập kho":
            last_in_display = f"{last_in_str} (+{_fmt_int(last_in_qty)} đv)"
        else:
            last_in_display = last_in_str

        prod_name = prod["name"] if prod else self._product_name_for_sku(resolved_sku, fallback=resolved_sku)
        cur_stock = prod["quantity_on_hand"] if prod else alert_item["current_stock"]

        lines = [f"Thông tin sản phẩm đã quét — {self._sku_with_name(resolved_sku, prod_name)} (Smart WH)"]
        id_suffix = (
            f" · Mã nhận diện ({prod['identifier_type']}): {prod['matched_identifier']}"
            if prod and prod.get("matched_identifier")
            else f" · Mã quét: {code}"
        )
        lines.append(f"- Tên sản phẩm: {prod_name}{id_suffix}")
        lines.append(
            f"- Tồn kho hiện tại: **{_fmt_int(cur_stock)}** đơn vị · Trạng thái: {status_vi}"
        )
        lines.append(f"- Ngày giờ nhập gần nhất: {last_in_display}")

        if alert_item:
            dos = f"{_fmt_dec(alert_item['days_of_supply'])} ngày" if alert_item["days_of_supply"] is not None else "∞"
            action = _action_text(alert_item["risk_level"], float(alert_item.get("recommended_order_qty", 0.0)))
            lines.append(
                f"- Dự báo ({alert_item['horizon_days']}n): {_fmt_int(alert_item['total_forecast_demand'])} · "
                f"DoS: {dos} · Mức rủi ro: {_risk_vi(alert_item['risk_level'])}"
            )
            lines.append(f"- Đề xuất AI: {action}")

        ctx = _to_context_skus(alerts["items"]) if alerts.get("items") else [
            {"sku_id": resolved_sku, "warehouse_id": warehouse_id or "MAIN_WMS"}
        ]
        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "SCAN_LOOKUP",
            "data_sources": ["Quét mã QR / Barcode", "Kho vận hành thực tế", "Dự báo nhu cầu AI"],
            "suggested_questions": [
                f"Dự báo nhu cầu mã {resolved_sku} trong 21 ngày tới?",
                f"Đề xuất xử lý cho mã {resolved_sku}?",
            ],
            "last_listed_skus": ctx,
            "_resolved_sku": resolved_sku,
            "structured_data": {
                "scanned_code": code,
                "found": True,
                "product": prod,
                "alert": alert_item,
            },
        }

    def _handle_image_lookup(
        self,
        *,
        raw_msg: str,
        norm: str,
        sku: str | None,
        warehouse_id: str | None,
        horizon_days: int,
        images: list[dict[str, Any]],
        prev_context: list[dict[str, str]],
    ) -> dict[str, Any]:
        image_names = [str(img.get("name") or "anh-kho.png").strip() for img in images]
        has_data_url = any(bool(img.get("data_url")) for img in images)
        explicit_receipt_mode = any(str(img.get("mode") or "").lower() == "receipt" for img in images) or _contains_any_phrase(
            norm, ("hoa don", "bien lai", "don hang", "phieu nhap", "phieu xuat", "chung tu", "doi chieu")
        )

        # 1. If image is a receipt/order/invoice (or has raw image bytes without a direct QR barcode), run Vision/OCR receipt cross-check
        detected_codes = [str(img.get("detected_code") or "").strip() for img in images if img.get("detected_code")]
        if explicit_receipt_mode or (has_data_url and not detected_codes):
            live_catalog = (
                self.repo.list_live_products_with_inbound()
                if hasattr(self.repo, "list_live_products_with_inbound")
                else []
            )
            if not live_catalog and hasattr(self.repo, "list_live_products_with_risk"):
                live_catalog = self.repo.list_live_products_with_risk(only_at_risk=False, limit=None).get("items", [])

            ocr_res = analyze_receipt_images(
                images=images,
                catalog_products=live_catalog,
                caption=raw_msg,
            )
            extracted = ocr_res.get("items", [])
            invoice_time = ocr_res.get("invoice_time") or "Không hiển thị trên ảnh"

            if extracted:
                lines = [
                    "Kết quả đọc ảnh đơn hàng / biên lai & đối chiếu kho (Smart WH)",
                    f"- Ảnh đính kèm: {', '.join(image_names)} · Thời gian in hóa đơn / lập chứng từ: **{invoice_time}**",
                    f"- Trích xuất được **{len(extracted)}** mặt hàng ({ocr_res['matched_count']} khớp danh mục kho Smart WH):",
                    "",
                    "| # | Tên sản phẩm / SKU | SL trên biên lai | Tồn kho hiện tại | Ngày giờ nhập gần nhất | Thời gian in hóa đơn |",
                    "|---|---|---|---|---|---|",
                ]
                matched_ctx_items: list[dict[str, Any]] = []
                for idx, item in enumerate(extracted, start=1):
                    label_cell = (
                        f"**{item['sku_id']}** · {item['product_name']}"
                        if item["matched"]
                        else f"{item['product_name']} ({item['sku_id']})"
                    )
                    qty_cell = (
                        f"{_fmt_int(item['receipt_qty'])}"
                        if item["receipt_qty"] is not None
                        else "Không hiển thị trên ảnh"
                    )
                    stock_cell = (
                        f"{_fmt_int(item['current_stock'])}"
                        if item["current_stock"] is not None
                        else "Chưa có trong kho"
                    )
                    lines.append(
                        f"| {idx} | {label_cell} | {qty_cell} | {stock_cell} | "
                        f"{item['last_inbound_at']} | {invoice_time} |"
                    )
                    if item["matched"]:
                        matched_ctx_items.append({"sku_id": item["sku_id"], "warehouse_id": warehouse_id or "MAIN_WMS"})

                first_sku = matched_ctx_items[0]["sku_id"] if matched_ctx_items else None
                return {
                    "reply": "\n".join(lines),
                    "in_scope": True,
                    "intent": "RECEIPT_ANALYSIS",
                    "data_sources": ["Phân tích ảnh hóa đơn / biên lai (OCR)", "Kho vận hành thực tế"],
                    "suggested_questions": [
                        f"Đề xuất xử lý cho {len(matched_ctx_items)} sản phẩm trên?" if matched_ctx_items else "Tổng quan tồn kho hiện tại?",
                        f"Dự báo nhu cầu mã {first_sku} trong 14 ngày tới?" if first_sku else "Top 10 sản phẩm cần nhập gấp?",
                    ],
                    "last_listed_skus": matched_ctx_items or prev_context,
                    "_resolved_sku": first_sku,
                    "structured_data": {
                        "images": image_names,
                        "invoice_time": invoice_time,
                        "ocr_engine": ocr_res.get("ocr_engine"),
                        "matched_count": ocr_res["matched_count"],
                        "total_count": len(extracted),
                        "items": extracted,
                    },
                }

        # 2. Single-product QR/Barcode or filename SKU lookup
        for img in images:
            if not detected_codes:
                from_name, _ = extract_entities(str(img.get("name") or ""))
                if from_name:
                    detected_codes.append(from_name)

        candidate = sku or (detected_codes[0] if detected_codes else None)
        if candidate:
            res = self._handle_scanned_product(
                scanned_code=candidate,
                warehouse_id=warehouse_id,
                prev_context=prev_context,
            )
            res["intent"] = "IMAGE_LOOKUP"
            res["data_sources"] = ["Phân tích ảnh tem/QR", "Kho vận hành thực tế", "Dự báo nhu cầu AI"]
            return res

        # 3. No receipt items and no barcode/SKU detected
        lines = [
            f"Đã nhận {len(images)} ảnh đính kèm ({', '.join(image_names)}) nhưng chưa trích xuất được sản phẩm hoặc mã SKU rõ nét trên ảnh.",
            "- Thời gian in hóa đơn / lập chứng từ: Không hiển thị trên ảnh.",
            "- Gợi ý: tải ảnh hóa đơn/biên lai rõ chữ (có tên sản phẩm hoặc mã SKU và số lượng), hoặc dùng nút Quét sản phẩm (Camera) cho tem QR/Barcode.",
        ]
        if raw_msg:
            lines.append(f"- Ghi chú kèm theo: {raw_msg}")
        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "IMAGE_LOOKUP",
            "data_sources": ["Phân tích ảnh đính kèm"],
            "suggested_questions": [
                "Kiểm tra tồn kho và gợi ý nhập cho mã SW-BEP-002?",
                "Top 10 sản phẩm có nguy cơ cạn hàng cần nhập gấp?",
            ],
            "last_listed_skus": prev_context,
            "_resolved_sku": None,
            "structured_data": {
                "images": image_names,
                "invoice_time": "Không hiển thị trên ảnh",
                "detected_codes": [],
                "resolved_sku": None,
            },
        }

    def _get_warehouse_sku_counts(self, warehouse_id: str | None = None) -> tuple[int, int, dict[str, Any]]:
        """Return (active_skus, total_skus, live_info) for real Smart WH or a specific warehouse."""
        if not warehouse_id or warehouse_id.upper() == "MAIN_WMS":
            if hasattr(self.repo, "list_live_products_with_risk"):
                live_list = self.repo.list_live_products_with_risk(only_at_risk=False, limit=1)
                if live_list.get("available") and int(live_list.get("total_products", 0)) > 0:
                    return (
                        int(live_list.get("active_products", 0)),
                        int(live_list.get("total_products", 0)),
                        live_list,
                    )
            live = self.repo.get_live_wms_summary()
            if live.get("available") and int(live.get("total_products", 0)) > 0:
                return (
                    int(live.get("active_products", 0)),
                    int(live.get("total_products", 0)),
                    live,
                )

        alerts_meta = self.repo.list_risk_alerts(
            warehouse_id=warehouse_id,
            distinct_sku=(warehouse_id is None),
            limit=1,
        )
        total = int(alerts_meta.get("total", 0))
        return total, total, {}

    def _build_exceeds_total_reply(
        self,
        *,
        intent: str,
        requested_limit: int,
        active_skus: int,
        total_skus: int,
        live_info: dict[str, Any],
        warehouse_id: str | None,
        prev_context: list[dict[str, str]],
    ) -> dict[str, Any]:
        scope_text = (
            f"tại kho {_wh_label(warehouse_id)}" if warehouse_id else "trong kho Smart WH"
        )
        lines = [
            f"Số lượng yêu cầu (**{_fmt_int(requested_limit)}** sản phẩm) vượt quá số sản phẩm hiện có {scope_text}.",
            f"- Tổng số sản phẩm hiện có trong hệ thống: **{_fmt_int(active_skus)}** SKU đang hoạt động (tổng danh mục: {_fmt_int(total_skus)} SKU).",
        ]
        if live_info.get("available"):
            lines.append(
                f"- Tổng tồn kho hiện tại: {_fmt_int(live_info.get('total_stock_units'))} đơn vị · "
                f"Hết hàng (= 0): {_fmt_int(live_info.get('out_of_stock_products', 0))} SKU."
            )
        lines.append("")
        lines.append(
            f"Vui lòng điều chỉnh lại số lượng yêu cầu (từ 1 đến {_fmt_int(active_skus)} sản phẩm) "
            f"hoặc yêu cầu xem toàn bộ {_fmt_int(active_skus)} sản phẩm hiện có trong kho."
        )
        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": intent,
            "data_sources": ["Kho vận hành thực tế", "Cảnh báo rủi ro tồn kho"],
            "suggested_questions": [
                f"Số lượng sản phẩm hiện có trong kho?",
                f"Cho tôi danh sách {min(50, active_skus)} sản phẩm có nhu cầu cao sắp tới?",
            ],
            "last_listed_skus": prev_context,
            "structured_data": {
                "exceeded_total_skus": True,
                "requested_limit": requested_limit,
                "active_skus": active_skus,
                "total_skus": total_skus,
                "returned_count": 0,
            },
        }

    def _handle_model_metrics_redirect(self, prev_context: list[dict[str, str]] | None = None) -> dict[str, Any]:
        return {
            "reply": (
                "Thông số đánh giá kỹ thuật mô hình chỉ lưu phục vụ báo cáo kỹ thuật và màn hình Dự báo AI, "
                "không hiển thị trong luồng hỏi đáp vận hành kho.\n\n"
                "Bạn có thể hỏi trực tiếp về tồn kho hiện tại, dự báo nhu cầu theo mã SKU hoặc đề xuất nhập bổ sung."
            ),
            "in_scope": True,
            "intent": "MODEL_METRICS",
            "data_sources": [],
            "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
            "last_listed_skus": prev_context or [],
            "structured_data": None,
        }

    def _handle_auto_report(
        self,
        *,
        warehouse_id: str | None,
        horizon_days: int = 14,
        explicit_limit: int | None = None,
        prev_context: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Generate a grounded in-chat operational report using the exact same service/data as /reports."""
        if not hasattr(self.repo, "get_operational_inventory_report"):
            return self._handle_overview()

        scope_wh = warehouse_id or "MAIN_WMS"
        report = self.repo.get_operational_inventory_report(
            horizon_days=horizon_days,
            warehouse_id=scope_wh,
        )
        if not report.get("items") and warehouse_id is None:
            report = self.repo.get_operational_inventory_report(
                horizon_days=horizon_days,
                warehouse_id="ALL",
            )

        overview = report.get("overview") or {}
        fc_summary = report.get("forecast_summary") or {}
        flow_summary = report.get("flow_summary") or {}
        risk_dist = overview.get("risk_distribution") or {}
        all_items: list[dict[str, Any]] = list(report.get("items") or [])

        active_skus = int(overview.get("active_skus") or overview.get("total_skus") or len(all_items))
        total_skus = int(overview.get("total_skus") or active_skus)
        if explicit_limit is not None and active_skus > 0 and explicit_limit > active_skus:
            return self._build_exceeds_total_reply(
                intent="AUTO_REPORT",
                requested_limit=explicit_limit,
                active_skus=active_skus,
                total_skus=total_skus,
                live_info={
                    "available": True,
                    "total_stock_units": overview.get("total_current_stock"),
                    "out_of_stock_products": overview.get("out_of_stock_count", 0),
                },
                warehouse_id=warehouse_id,
                prev_context=prev_context or [],
            )

        target_limit = explicit_limit if explicit_limit is not None else 10
        # Preserve exact priority order returned by /reports (CRITICAL_STOCKOUT -> UNDERSTOCK -> OVERSTOCK -> HEALTHY)
        shown_items = all_items[:target_limit]
        horizon = int(fc_summary.get("horizon_days") or report.get("horizon_days") or horizon_days)
        scope_label = report.get("warehouse_scope_label") or _wh_label(scope_wh)

        crit_cnt = int(risk_dist.get("CRITICAL_STOCKOUT", 0))
        under_cnt = int(risk_dist.get("UNDERSTOCK", 0))
        over_cnt = int(risk_dist.get("OVERSTOCK", 0))
        healthy_cnt = int(risk_dist.get("HEALTHY", 0))
        oos_cnt = int(overview.get("out_of_stock_count", 0))
        open_alerts = int(overview.get("open_policy_alerts_count", 0))
        import_skus = int(overview.get("import_recommended_skus", 0))
        total_order = float(overview.get("total_recommended_order_qty", 0.0))
        over_skus = int(overview.get("overstock_hold_skus", 0))
        over_units = float(overview.get("total_overstock_units", 0.0))

        start_date = fc_summary.get("forecast_start_date") or "—"
        end_date = fc_summary.get("forecast_end_date") or "—"
        peak_date = fc_summary.get("peak_demand_date") or "—"

        lines: list[str] = [
            f"Báo cáo vận hành kho tự động — Kỳ {horizon} ngày tới ({scope_label})",
            (
                f"- Kỳ dự báo: {start_date} → {end_date} · "
                f"SKU hoạt động: **{_fmt_int(active_skus)}** · "
                f"Tổng tồn: **{_fmt_int(overview.get('total_current_stock'))}** đv · "
                f"Hết hàng (= 0): **{oos_cnt}** SKU"
            ),
            (
                f"- Phân bố rủi ro: Cạn gấp {crit_cnt} · Thiếu hàng {under_cnt} · "
                f"Thừa tồn {over_cnt} · Ổn định {healthy_cnt}"
                + (f" · Cảnh báo chính sách mở: {open_alerts}" if open_alerts > 0 else "")
            ),
            (
                f"- Dự báo nhu cầu ({horizon}n): {_fmt_int(fc_summary.get('total_forecast_demand'))} đv "
                f"(TB {_fmt_dec(fc_summary.get('avg_daily_demand'))}/ngày · Đỉnh {_fmt_dec(fc_summary.get('peak_daily_demand'))} ngày {peak_date}) · "
                f"Nhập/Xuất kỳ: {_fmt_int(flow_summary.get('inbound_qty'))} / {_fmt_int(flow_summary.get('outbound_qty'))}"
            ),
            (
                f"- Đề xuất AI: Cần nhập bổ sung **{import_skus}** SKU (tổng **+{_fmt_int(total_order)}** đv) · "
                f"Tạm ngừng nhập do thừa tồn: {over_skus} SKU ({_fmt_int(over_units)} đv)"
            ),
        ]

        if shown_items:
            lines.append("")
            lines.append(
                f"Danh sách {len(shown_items)} sản phẩm nổi bật theo thứ tự ưu tiên báo cáo "
                f"(trên tổng {len(all_items)} SKU):"
            )
            for idx, it in enumerate(shown_items, start=1):
                sku_code = str(it.get("sku_id") or "")
                prod_name = str(it.get("product_name") or self._product_name_for_sku(sku_code))
                sku_label = f"**{sku_code}**" if idx == 1 else sku_code
                dos_val = it.get("days_of_supply")
                dos_str = f"{_fmt_dec(dos_val)}n" if dos_val is not None else "∞"
                act_str = _action_text(
                    it.get("risk_level"),
                    float(it.get("recommended_order_qty") or 0.0),
                )
                lines.append(
                    f"{idx}. {sku_label} ({prod_name}) · "
                    f"Tồn: {_fmt_int(it.get('current_stock'))} · "
                    f"Dự báo ({horizon}n): {_fmt_int(it.get('total_forecast_demand'))} · "
                    f"DoS: {dos_str} · {_risk_vi(it.get('risk_level'))} · {act_str}"
                )
        else:
            lines.append("")
            lines.append("- Hiện chưa có mặt hàng nào trong phạm vi báo cáo này.")

        alt_horizons = [d for d in (7, 14, 21, 30) if d != horizon][:2]
        suggestions = [f"Lập báo cáo tự động kỳ {d} ngày tới" for d in alt_horizons]
        if len(shown_items) >= 3:
            suggestions.append("Sản phẩm thứ 3 trên đó là sản phẩm gì?")
        elif shown_items:
            suggestions.append("Đề xuất xử lý cho danh sách trên?")

        grounded_items = self._build_listed_items(shown_items)
        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "AUTO_REPORT",
            "data_sources": ["Báo cáo vận hành Smart WH", "Kho vận hành thực tế", "Dự báo nhu cầu AI"],
            "suggested_questions": suggestions,
            "listed_items": grounded_items,
            "last_listed_skus": _to_context_skus(shown_items),
            "structured_data": {
                "report_link": "/reports",
                "horizon_days": horizon,
                "warehouse_scope": report.get("warehouse_scope") or scope_wh,
                "warehouse_scope_label": scope_label,
                "returned_count": len(shown_items),
                "total_items": len(all_items),
                "overview": overview,
                "forecast_summary": fc_summary,
                "flow_summary": flow_summary,
                "items": shown_items,
            },
        }

    def _handle_action_recommendation(
        self,
        norm: str,
        sku: str | None,
        warehouse_id: str | None,
        explicit_limit: int | None,
        randomize: bool,
        context_skus: list[dict[str, str]],
    ) -> dict[str, Any]:
        use_context = bool(context_skus) and (
            _references_previous_context(norm)
            or (
                not sku
                and not warehouse_id
                and not randomize
                and not _contains_any_phrase(
                    norm,
                    (
                        "overstock",
                        "du thua",
                        "thua ton",
                        "ton kho cao",
                        "ton cao",
                        "ton dong",
                        "cham luan chuyen",
                        "vuot muc",
                        "vuot muc an toan",
                        "vuot nguong an toan",
                        "khong an toan",
                        "can hang",
                        "thieu hang",
                        "thieu hut",
                        "nhap gap",
                        "het hang",
                        "ban chay",
                    ),
                )
            )
        )

        items: list[dict[str, Any]] = []
        used_context_mode = False

        if use_context and hasattr(self.repo, "get_risk_items_for_context"):
            target_ctx = context_skus[:explicit_limit] if explicit_limit is not None else context_skus
            items = self.repo.get_risk_items_for_context(target_ctx)
            used_context_mode = bool(items)

        if not items:
            active_skus, total_skus, live_info = self._get_warehouse_sku_counts(warehouse_id)
            if not sku and explicit_limit is not None and active_skus > 0 and explicit_limit > active_skus:
                return self._build_exceeds_total_reply(
                    intent="ACTION_RECOMMENDATION",
                    requested_limit=explicit_limit,
                    active_skus=active_skus,
                    total_skus=total_skus,
                    live_info=live_info,
                    warehouse_id=warehouse_id,
                    prev_context=context_skus,
                )

            target_limit = explicit_limit if explicit_limit is not None else 10
            if sku:
                res = self.repo.list_risk_alerts(sku_id=sku, warehouse_id=warehouse_id, limit=5)
                items = res.get("items", [])
            else:
                risk_filter: str | None = None
                risk_levels: list[str] | None = None
                if _contains_any_phrase(
                    norm,
                    (
                        "overstock",
                        "du thua",
                        "thua ton",
                        "ton kho cao",
                        "ton cao",
                        "ton dong",
                        "cham luan chuyen",
                        "vuot muc",
                        "vuot muc an toan",
                        "vuot nguong an toan",
                        "khong an toan",
                    ),
                ):
                    risk_filter = "OVERSTOCK"
                elif _contains_any_phrase(norm, ("can hang", "nhap gap", "stockout")):
                    risk_filter = "CRITICAL_STOCKOUT"
                elif _contains_any_phrase(norm, ("thieu hang", "thieu hut", "understock")):
                    risk_levels = ["CRITICAL_STOCKOUT", "UNDERSTOCK"]
                elif _contains_any_phrase(norm, ("het hang",)):
                    risk_levels = ["CRITICAL_STOCKOUT", "UNDERSTOCK"]

                preferred_source = "wms_live" if warehouse_id is None else None
                res = self.repo.list_risk_alerts(
                    risk_level=risk_filter,
                    risk_levels=risk_levels,
                    warehouse_id=warehouse_id,
                    source_dataset=preferred_source,
                    sort_by="risk",
                    randomize=randomize,
                    distinct_sku=warehouse_id is None,
                    limit=target_limit,
                )
                items = res.get("items", [])
                if not items and preferred_source is not None:
                    res = self.repo.list_risk_alerts(
                        risk_level=risk_filter,
                        risk_levels=risk_levels,
                        warehouse_id=warehouse_id,
                        sort_by="risk",
                        randomize=randomize,
                        distinct_sku=warehouse_id is None,
                        limit=target_limit,
                    )
                    items = res.get("items", [])

        if not items:
            return {
                "reply": "Chưa có dữ liệu tồn kho/dự báo cho danh sách yêu cầu để lập đề xuất xử lý.",
                "in_scope": True,
                "intent": "ACTION_RECOMMENDATION",
                "data_sources": ["Cảnh báo rủi ro tồn kho"],
                "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
                "last_listed_skus": context_skus,
                "structured_data": {"used_context": used_context_mode, "items": []},
            }

        need_order_items = [it for it in items if it["risk_level"] in ("CRITICAL_STOCKOUT", "UNDERSTOCK")]
        overstock_items = [it for it in items if it["risk_level"] == "OVERSTOCK"]
        healthy_items = [it for it in items if it["risk_level"] == "HEALTHY"]
        total_order_qty = sum(float(it.get("recommended_order_qty", 0.0)) for it in need_order_items)

        title = (
            f"Đề xuất xử lý cho {len(items)} sản phẩm từ danh sách vừa nêu (Smart WH)"
            if used_context_mode
            else f"Đề xuất xử lý tồn kho & nhập hàng cho {len(items)} SKU (Smart WH)"
        )
        lines: list[str] = [
            title,
            (
                f"- Cần nhập bổ sung: {len(need_order_items)} SKU (tổng **+{_fmt_int(total_order_qty)}** đơn vị) · "
                f"Thừa tồn (tạm ngừng nhập): {len(overstock_items)} SKU · Ổn định (theo dõi): {len(healthy_items)} SKU"
            ),
            "",
            "| # | SKU | Sản phẩm | Kho | Tồn | Dự báo | Tồn an toàn | Trạng thái | Đề xuất xử lý |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for idx, it in enumerate(items, start=1):
            sku_cell = f"**{it['sku_id']}**" if idx == 1 else it["sku_id"]
            prod_name = it.get("product_name") or it.get("name") or self._product_name_for_sku(it["sku_id"])
            action_cell = _action_text(it["risk_level"], float(it.get("recommended_order_qty", 0.0)))
            lines.append(
                f"| {idx} | {sku_cell} | {prod_name} | {_wh_label(it['warehouse_id'])} | "
                f"{_fmt_int(it['current_stock'])} | {_fmt_int(it['total_forecast_demand'])} ({it['horizon_days']}n) | "
                f"{_fmt_int(it['safety_stock'])} | {_risk_vi(it['risk_level'])} | {action_cell} |"
            )

        lines.append("")
        lines.append(
            "Nguyên tắc áp dụng: Thiếu/cạn hàng → nhập theo dự báo + tồn an toàn · Thừa tồn → tạm ngừng nhập (0), ưu tiên đẩy xuất/điều chuyển · Ổn định → duy trì theo dõi (0)."
        )

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "ACTION_RECOMMENDATION",
            "data_sources": ["Cảnh báo rủi ro tồn kho", "Dự báo nhu cầu AI"],
            "suggested_questions": [
                "Top sản phẩm có nguy cơ cạn hàng cần nhập gấp?",
                "Cho tôi danh sách 10 sản phẩm có khả năng bán chạy những ngày sắp tới?",
            ],
            "last_listed_skus": _to_context_skus(items),
            "structured_data": {
                "used_context": used_context_mode,
                "returned_count": len(items),
                "need_order_count": len(need_order_items),
                "overstock_count": len(overstock_items),
                "healthy_count": len(healthy_items),
                "total_recommended_order_qty": round(total_order_qty, 2),
                "items": items,
            },
        }

    def _handle_forecast(
        self, sku: str | None, warehouse_id: str | None, horizon_days: int
    ) -> dict[str, Any]:
        resolved_sku = sku
        resolved_wh = warehouse_id
        resolved_src: str | None = None

        if resolved_sku and not resolved_wh:
            matches = self.repo.find_series_for_sku(resolved_sku)
            if matches:
                # Prefer operational warehouse series first when available
                matches.sort(key=lambda m: (0 if m["source_dataset"] == "wms_live" else 1, m["warehouse_id"]))
                resolved_sku = matches[0]["sku_id"]
                resolved_wh = matches[0]["warehouse_id"]
                resolved_src = matches[0]["source_dataset"]
        elif not resolved_sku:
            alerts = self.repo.list_risk_alerts(limit=1)
            if alerts["items"]:
                top = alerts["items"][0]
                resolved_sku = top["sku_id"]
                resolved_wh = resolved_wh or top["warehouse_id"]
                resolved_src = top["source_dataset"]

        if not resolved_sku or not resolved_wh:
            return {
                "reply": (
                    "Chưa xác định được mã SKU và kho cần dự báo.\n"
                    "Vui lòng nhập rõ mã SKU và số ngày, ví dụ: Dự báo nhu cầu mã SW-BEP-001 trong 21 ngày tới."
                ),
                "in_scope": True,
                "intent": "SKU_FORECAST",
                "data_sources": ["Dữ liệu lịch sử kho"],
                "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
                "last_listed_skus": [],
                "structured_data": None,
            }

        history_df = self.repo.get_series_history(
            sku_id=resolved_sku, warehouse_id=resolved_wh, source_dataset=resolved_src
        )
        if history_df.empty:
            return {
                "reply": (
                    f"Chưa có dữ liệu lịch sử cho mã {resolved_sku} tại kho {resolved_wh}. "
                    "Vui lòng kiểm tra danh sách SKU khả dụng tại màn hình Dự báo AI."
                ),
                "in_scope": True,
                "intent": "SKU_FORECAST",
                "data_sources": ["Dữ liệu lịch sử kho"],
                "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
                "last_listed_skus": [],
                "structured_data": None,
            }

        bundle = load_model_bundle(self.artifacts_dir, model_name="champion")
        resolved_src_final = str(history_df["source_dataset"].iloc[-1])
        live_pol = (
            self.repo.get_live_policy_for_sku(resolved_sku)
            if resolved_src_final == "wms_live" and hasattr(self.repo, "get_live_policy_for_sku")
            else None
        )
        fc = forecast_series(
            bundle=bundle,
            series_df=history_df,
            sku_id=resolved_sku,
            warehouse_id=resolved_wh,
            source_dataset=resolved_src,
            horizon_days=horizon_days,
            lead_time_days=(
                live_pol["lead_time_days"]
                if live_pol and live_pol.get("lead_time_days") is not None
                else 7
            ),
            current_stock_override=live_pol["quantity_on_hand"] if live_pol else None,
            policy_max_stock=live_pol.get("maximum_quantity") if live_pol else None,
            policy_min_stock=live_pol.get("minimum_quantity") if live_pol else None,
            policy_safety_stock=live_pol.get("safety_stock") if live_pol else None,
        )
        ra = fc["risk_assessment"]
        dos_text = f"{_fmt_dec(ra['days_of_supply'])} ngày" if ra["days_of_supply"] is not None else "Không giới hạn"
        resolved_prod_name = (live_pol.get("name") if live_pol else None) or self._get_product_names_map().get(
            resolved_sku.upper()
        )
        prod_suffix = f" ({resolved_prod_name})" if resolved_prod_name else ""
        order_qty = ra["recommended_order_qty"]
        order_str = f"**+{_fmt_int(order_qty)}** đơn vị" if order_qty > 0 else "0 đơn vị"

        lines = [
            f"Dự báo nhu cầu — **{resolved_sku}**{prod_suffix} · {_wh_label(resolved_wh)} · Kỳ {horizon_days} ngày tới",
            f"- Dự báo {horizon_days} ngày: {_fmt_dec(fc['total_predicted_demand'])} · TB: {_fmt_dec(fc['avg_daily_demand'])}/ngày · Cao điểm: {_fmt_dec(fc['peak_daily_demand'])}/ngày",
            f"- Tồn hiện tại: {_fmt_int(fc['current_stock'])} · DoS: {dos_text} · Tồn an toàn: {_fmt_int(ra['safety_stock'])} · ROP: {_fmt_int(ra['reorder_point'])}",
            f"- Mức rủi ro: {_risk_vi(ra['risk_level'])} · Gợi ý nhập: {order_str}",
        ]
        if live_pol:
            lines.append(
                f"Đối chiếu chính sách kho thực tế (public): Tồn tối thiểu {_fmt_int(live_pol.get('minimum_quantity'))} · "
                f"Tồn tối đa {_fmt_int(live_pol.get('maximum_quantity'))} · Lead time {ra['lead_time_days']} ngày."
            )

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "SKU_FORECAST",
            "data_sources": ["Dữ liệu lịch sử kho", "Dự báo nhu cầu AI"],
            "suggested_questions": [
                f"Đề xuất xử lý cho mã {resolved_sku}?",
                "Top sản phẩm có nguy cơ cạn hàng cần nhập gấp?",
            ],
            "last_listed_skus": [{"sku_id": resolved_sku, "warehouse_id": resolved_wh}],
            "structured_data": fc,
        }

    def _handle_high_demand_list(
        self,
        warehouse_id: str | None,
        limit: int = DEFAULT_LIST_LIMIT,
        explicit_limit: int | None = None,
        randomize: bool = False,
        prev_context: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        active_skus, total_skus, live_info = self._get_warehouse_sku_counts(warehouse_id)
        if explicit_limit is not None and active_skus > 0 and explicit_limit > active_skus:
            return self._build_exceeds_total_reply(
                intent="HIGH_DEMAND_LIST",
                requested_limit=explicit_limit,
                active_skus=active_skus,
                total_skus=total_skus,
                live_info=live_info,
                warehouse_id=warehouse_id,
                prev_context=prev_context or [],
            )

        preferred_source = "wms_live" if warehouse_id is None else None
        result = self.repo.list_risk_alerts(
            warehouse_id=warehouse_id,
            source_dataset=preferred_source,
            min_avg_daily_forecast=0.01,
            sort_by="demand_desc",
            randomize=randomize,
            distinct_sku=warehouse_id is None,
            limit=limit,
        )
        items = result.get("items", [])
        if not items and preferred_source is not None:
            result = self.repo.list_risk_alerts(
                warehouse_id=warehouse_id,
                min_avg_daily_forecast=0.01,
                sort_by="demand_desc",
                randomize=randomize,
                distinct_sku=warehouse_id is None,
                limit=limit,
            )
            items = result.get("items", [])
        total_eligible = int(result.get("total", len(items)))
        horizon = items[0]["horizon_days"] if items else 14
        total_fc = sum(float(it["total_forecast_demand"]) for it in items)
        total_order = sum(float(it["recommended_order_qty"]) for it in items)

        mode_label = (
            f"Chọn ngẫu nhiên {len(items)} sản phẩm có nhu cầu tiêu thụ cao (Smart WH)"
            if randomize
            else f"Top {len(items)} sản phẩm dự kiến bán chạy / nhu cầu xuất cao nhất (Smart WH)"
        )
        lines: list[str] = [mode_label]
        if items:
            lines.append(
                f"- Tổng dự báo nhóm hiển thị ({horizon} ngày tới): {_fmt_int(total_fc)} đơn vị · "
                f"Tổng gợi ý nhập: **{_fmt_int(total_order)}** đơn vị"
            )
            if len(items) < limit:
                lines.append(
                    f"- Ghi chú: Hiện có {len(items)} sản phẩm có dự báo nhu cầu > 0 "
                    f"(trên tổng {active_skus or total_eligible} SKU hoạt động toàn kho), ít hơn mức yêu cầu {limit}. "
                    f"Hiển thị đầy đủ cả {len(items)} sản phẩm thỏa điều kiện."
                )
            lines.append("")
            lines.append("| # | SKU | Sản phẩm | Kho | Dự báo | TB/ngày | Tồn | DoS | Mức rủi ro | Gợi ý nhập |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for idx, it in enumerate(items, start=1):
                sku_cell = f"**{it['sku_id']}**" if idx == 1 else it["sku_id"]
                prod_name = it.get("product_name") or it.get("name") or self._product_name_for_sku(it["sku_id"])
                dos_cell = f"{_fmt_dec(it['days_of_supply'])}n" if it["days_of_supply"] is not None else "∞"
                order_val = float(it["recommended_order_qty"])
                order_cell = f"**+{_fmt_int(order_val)}**" if order_val > 0 else "0"
                lines.append(
                    f"| {idx} | {sku_cell} | {prod_name} | {_wh_label(it['warehouse_id'])} | "
                    f"{_fmt_int(it['total_forecast_demand'])} ({it['horizon_days']}n) | "
                    f"{_fmt_dec(it['avg_daily_forecast'])} | {_fmt_int(it['current_stock'])} | "
                    f"{dos_cell} | {_risk_vi(it['risk_level'])} | {order_cell} |"
                )
            if randomize:
                lines.append("")
                lines.append(
                    f"Nguồn lọc: chọn ngẫu nhiên từ nhóm sản phẩm có dự báo nhu cầu cao (tổng {total_eligible} SKU đủ điều kiện)."
                )
        else:
            lines.append("- Chưa có dữ liệu dự báo nhu cầu phù hợp.")

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "HIGH_DEMAND_LIST",
            "data_sources": ["Dự báo nhu cầu AI", "Cảnh báo rủi ro tồn kho"],
            "suggested_questions": [
                f"Đề xuất xử lý cho {len(items)} sản phẩm trên?",
                "Chọn 10 sản phẩm bất kỳ có nguy cơ tồn kho hoặc nhu cầu nhập cao?",
            ],
            "last_listed_skus": _to_context_skus(items),
            "structured_data": {
                "requested_limit": limit,
                "returned_count": len(items),
                "randomized": randomize,
                "items": items,
            },
        }

    def _handle_risk_alerts(
        self,
        norm: str,
        sku: str | None,
        warehouse_id: str | None,
        limit: int = DEFAULT_LIST_LIMIT,
        explicit_limit: int | None = None,
        randomize: bool = False,
        prev_context: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        active_skus, total_skus, live_info = self._get_warehouse_sku_counts(warehouse_id)
        if not sku and explicit_limit is not None and active_skus > 0 and explicit_limit > active_skus:
            return self._build_exceeds_total_reply(
                intent="RISK_ALERTS",
                requested_limit=explicit_limit,
                active_skus=active_skus,
                total_skus=total_skus,
                live_info=live_info,
                warehouse_id=warehouse_id,
                prev_context=prev_context or [],
            )

        risk_filter: str | None = None
        risk_levels: list[str] | None = None
        min_order: float | None = None
        sort_by = "risk"
        alert_branch = "GENERAL_RISK_OVERVIEW"

        effective_limit = explicit_limit if explicit_limit is not None else DEFAULT_LIST_LIMIT

        wants_shortage = _contains_any_phrase(
            norm,
            (
                "thieu hut",
                "thieu hang",
                "can hang",
                "het hang",
                "ton thap",
                "ton kho thap",
                "sap het",
                "stockout",
                "understock",
                "critical",
                "nghiem trong",
                "nhap gap",
            ),
        )
        wants_high_risk_overstock_phrasing = _contains_any_phrase(
            norm,
            (
                "nguy co cao ve ton kho",
                "nguy co cao ve ton",
                "nguy co cao ton kho",
                "rui ro cao ve ton kho",
                "rui ro cao ve ton",
            ),
        ) or (
            _contains_any_phrase(norm, ("nguy co cao", "rui ro cao", "nguy co lon"))
            and _contains_any_phrase(norm, ("ton kho", "ton"))
            and not wants_shortage
        )
        wants_overstock = wants_high_risk_overstock_phrasing or _contains_any_phrase(
            norm,
            (
                "overstock",
                "ton kho cao",
                "ton kho qua cao",
                "ton cao",
                "nguy co ton kho cao",
                "thua ton",
                "du thua",
                "du ton",
                "ton dong",
                "cham luan chuyen",
                "vuot muc",
                "vuot muc an toan",
                "vuot nguong an toan",
                "khong an toan",
            ),
        )
        wants_high_order = _contains_any_phrase(norm, ("nhu cau nhap", "nhu cau nhap cao", "goi y nhap", "bo sung"))
        wants_attention = _contains_any_phrase(
            norm,
            ("can chu y", "chu y", "can luu y", "luu y", "dang chu y", "can quan tam", "uu tien"),
        )
        is_overview_request = (
            _contains_any_phrase(norm, ("tong quan", "hien trang", "toan kho", "phan bo"))
            and explicit_limit is None
            and not wants_attention
        )

        # Branch 2: High stock / overstock / above-safety-threshold alerts (STRICTLY OVERSTOCK only)
        if wants_overstock and not (wants_shortage or wants_high_order):
            alert_branch = "OVERSTOCK_ALERT"
            risk_filter = "OVERSTOCK"
            sort_by = "overstock_desc"
        # Branch 1: Shortage / stockout alerts (STRICTLY CRITICAL_STOCKOUT & UNDERSTOCK only)
        elif wants_shortage or wants_high_order:
            alert_branch = "SHORTAGE_ALERT"
            risk_levels = ["CRITICAL_STOCKOUT", "UNDERSTOCK"]
            if wants_high_order and not wants_shortage:
                min_order = 1.0
                sort_by = "order_desc"
            else:
                sort_by = "shortage_asc"
        # Attention / priority list request (e.g. "cho tôi danh sách 9 nhóm sản phẩm cần chú ý")
        elif wants_attention:
            alert_branch = "ATTENTION_LIST"
            risk_levels = ["CRITICAL_STOCKOUT", "UNDERSTOCK", "OVERSTOCK"]
            sort_by = "risk"
        # Branch 3: General inventory risk overview across all 4 groups
        else:
            alert_branch = "GENERAL_RISK_OVERVIEW"
            sort_by = "risk"

        preferred_source = "wms_live" if (warehouse_id is None and sku is None) else None
        overall_alerts = self.repo.list_risk_alerts(
            warehouse_id=warehouse_id, sku_id=sku, source_dataset=preferred_source, limit=1
        )
        if preferred_source is not None and int(overall_alerts.get("total", 0)) == 0:
            preferred_source = None
            overall_alerts = self.repo.list_risk_alerts(
                warehouse_id=warehouse_id, sku_id=sku, limit=1
            )

        alerts = self.repo.list_risk_alerts(
            risk_level=risk_filter,
            risk_levels=risk_levels,
            warehouse_id=warehouse_id,
            sku_id=sku,
            source_dataset=preferred_source,
            min_recommended_order=min_order,
            sort_by=sort_by,
            randomize=randomize,
            distinct_sku=(warehouse_id is None and sku is None),
            limit=effective_limit,
        )
        live = self.repo.get_live_wms_summary()

        summary = overall_alerts.get("summary", {}) or alerts.get("summary", {})
        items = alerts.get("items", [])
        eligible_total = int(alerts.get("total", len(items)))

        total_order = sum(float(info.get("total_recommended_order_qty", 0.0)) for info in summary.values())
        shown_order = sum(float(it.get("recommended_order_qty", 0.0)) for it in items)
        crit_cnt = summary.get("CRITICAL_STOCKOUT", {}).get("count", 0)
        under_cnt = summary.get("UNDERSTOCK", {}).get("count", 0)
        over_cnt = summary.get("OVERSTOCK", {}).get("count", 0)
        healthy_cnt = summary.get("HEALTHY", {}).get("count", 0)

        lines: list[str] = []
        if alert_branch == "ATTENTION_LIST":
            if randomize:
                lines.append(f"Danh sách ngẫu nhiên {len(items)} sản phẩm cần chú ý (Smart WH)")
            else:
                lines.append(f"Danh sách {len(items)} sản phẩm cần chú ý (Smart WH)")
            lines.append(
                f"- Tiêu chí: sắp xếp theo mức độ ưu tiên rủi ro (cạn hàng nghiêm trọng → thiếu hàng → tồn dư thừa) · "
                f"Tổng gợi ý nhập nhóm hiển thị: **{_fmt_int(shown_order)}** đơn vị."
            )
        elif alert_branch == "OVERSTOCK_ALERT":
            if wants_high_risk_overstock_phrasing:
                prefix = "Danh sách ngẫu nhiên" if randomize else "Danh sách"
                lines.append(f"{prefix} {len(items)} sản phẩm có nguy cơ cao về tồn kho (Smart WH)")
            elif randomize:
                lines.append(f"Danh sách ngẫu nhiên {len(items)} sản phẩm tồn kho cao / thừa tồn (Smart WH)")
            else:
                lines.append(f"Danh sách {len(items)} sản phẩm tồn kho cao / thừa tồn (Smart WH)")
            lines.append(
                f"- Nhóm tồn kho cao / tồn dư thừa ({over_cnt} SKU), sắp xếp DoS & lượng tồn dư giảm dần · "
                "Khuyến nghị tạm ngừng nhập (0), ưu tiên đẩy xuất hoặc điều chuyển nội bộ."
            )
        elif alert_branch == "SHORTAGE_ALERT":
            shortage_cnt = crit_cnt + under_cnt
            if randomize:
                lines.append(f"Danh sách ngẫu nhiên {len(items)} sản phẩm có nguy cơ thiếu hụt / cạn hàng (Smart WH)")
            elif sort_by == "order_desc":
                lines.append(f"Danh sách {len(items)} sản phẩm có nhu cầu nhập bổ sung cao (Smart WH)")
            else:
                lines.append(f"Danh sách {len(items)} sản phẩm có nguy cơ thiếu hụt / cạn hàng (Smart WH)")
            lines.append(
                f"- Tiêu chí: lọc nhóm cạn hàng nghiêm trọng & thiếu hàng ({shortage_cnt} SKU), "
                f"sắp xếp cạn hàng nghiêm trọng → tồn thấp tăng dần · Gợi ý nhập nhóm hiển thị: **{_fmt_int(shown_order)}** đơn vị."
            )
        elif is_overview_request or (explicit_limit is None and not randomize):
            lines.append("Tổng quan rủi ro tồn kho (Smart WH)")
            if summary:
                lines.append(
                    f"- Cạn hàng nghiêm trọng: {crit_cnt} · Thiếu hàng: {under_cnt} · Tồn dư thừa: {over_cnt} · Ổn định: {healthy_cnt}"
                )
                lines.append(f"- Tổng gợi ý nhập bổ sung toàn kho: **{_fmt_int(total_order)}** đơn vị")
            else:
                lines.append("- Không có cảnh báo rủi ro nào khớp điều kiện lọc.")
        else:
            if randomize:
                lines.append(f"Danh sách ngẫu nhiên {len(items)} cảnh báo rủi ro tồn kho (Smart WH)")
            else:
                lines.append(f"Danh sách {len(items)} cảnh báo rủi ro ưu tiên (Smart WH)")
            lines.append(
                f"- Tiêu chí: sắp xếp ưu tiên xử lý trên toàn kho (cạn hàng nghiêm trọng → thiếu hàng → tồn dư thừa) · "
                f"Tổng gợi ý nhập nhóm hiển thị: **{_fmt_int(shown_order)}** đơn vị."
            )

        if items:
            if len(items) < effective_limit and explicit_limit is not None:
                lines.append(
                    f"- Ghi chú: Hiện có {len(items)} SKU thỏa điều kiện lọc "
                    f"(trên tổng {active_skus or overall_alerts.get('total', len(items))} SKU hoạt động toàn kho), "
                    f"ít hơn mức yêu cầu {effective_limit}. Hiển thị đầy đủ toàn bộ {len(items)} SKU thỏa điều kiện (không chèn thêm sản phẩm ngoài điều kiện)."
                )
            if is_overview_request or (alert_branch == "GENERAL_RISK_OVERVIEW" and explicit_limit is None and not randomize):
                lines.append("")
                lines.append(f"Top {len(items)} SKU ưu tiên xử lý trên toàn kho:")
            else:
                lines.append("")
            lines.append("| # | SKU | Sản phẩm | Kho | Mức rủi ro | Tồn | Dự báo | DoS | Tồn an toàn | Gợi ý nhập |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for idx, it in enumerate(items, start=1):
                sku_cell = f"**{it['sku_id']}**" if idx == 1 else it["sku_id"]
                prod_name = it.get("product_name") or it.get("name") or self._product_name_for_sku(it["sku_id"])
                dos_cell = f"{_fmt_dec(it['days_of_supply'])}n" if it["days_of_supply"] is not None else "∞"
                order_val = float(it["recommended_order_qty"])
                order_cell = f"**+{_fmt_int(order_val)}**" if order_val > 0 else "0"
                lines.append(
                    f"| {idx} | {sku_cell} | {prod_name} | {_wh_label(it['warehouse_id'])} | {_risk_vi(it['risk_level'])} | "
                    f"{_fmt_int(it['current_stock'])} | {_fmt_int(it['total_forecast_demand'])} ({it['horizon_days']}n) | "
                    f"{dos_cell} | {_fmt_int(it['safety_stock'])} | {order_cell} |"
                )
        elif not lines:
            lines.append("- Không có cảnh báo rủi ro nào khớp điều kiện lọc.")

        if live.get("available") and (is_overview_request or (alert_branch == "GENERAL_RISK_OVERVIEW" and explicit_limit is None)):
            open_cnt = sum(int(a["cnt"]) for a in live.get("open_alerts", []))
            lines.append("")
            lines.append(
                f"Đối chiếu kho thực tế (public): {open_cnt} cảnh báo chính sách đang mở trên {live['active_products']} SKU hoạt động."
            )

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "RISK_ALERTS",
            "data_sources": ["Cảnh báo rủi ro tồn kho", "Kho vận hành thực tế"],
            "suggested_questions": [
                f"Đề xuất xử lý cho {len(items)} sản phẩm trên?" if items else "Tổng quan tồn kho và cảnh báo rủi ro hiện tại?",
                "Cho tôi danh sách 10 sản phẩm có khả năng bán chạy những ngày sắp tới?",
            ],
            "last_listed_skus": _to_context_skus(items),
            "structured_data": {
                "alert_branch": alert_branch,
                "requested_limit": effective_limit,
                "returned_count": len(items),
                "randomized": randomize,
                "ml_alerts": alerts,
                "live_open_alerts": live.get("open_alerts", []),
            },
        }

    def _handle_inbound_outbound(
        self,
        sku: str | None,
        warehouse_id: str | None,
        prev_context: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        ml_flow = self.repo.get_ml_flow_summary(warehouse_id=warehouse_id, sku_id=sku)
        live = self.repo.get_live_wms_summary()

        filter_note = ""
        if sku or warehouse_id:
            sku_label = self._sku_with_name(sku) if sku else "tất cả SKU"
            filter_note = f" ({sku_label} · {_wh_label(warehouse_id) if warehouse_id else 'tất cả kho'})"

        lines = [
            f"Thống kê nhập – xuất – tồn 30 ngày gần nhất{filter_note}",
            f"- Nhập kho: {_fmt_int(ml_flow['inbound_30d'])} · Xuất kho: {_fmt_int(ml_flow['outbound_30d'])} · Tồn cuối kỳ: **{_fmt_int(ml_flow['latest_closing_stock'])}** (trên {ml_flow['series_count']} chuỗi)",
        ]
        if live.get("available") and not sku and not warehouse_id:
            tx = live["transactions"]
            lines.append(
                f"Đối chiếu sổ giao dịch thực tế (public): {_fmt_int(tx['total_count'])} giao dịch · "
                f"Tổng nhập {_fmt_int(tx['total_inbound'])} · Tổng xuất {_fmt_int(tx['total_outbound'])}."
            )

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "INBOUND_OUTBOUND",
            "data_sources": ["Dữ liệu nhập xuất kho", "Sổ giao dịch thực tế"],
            "suggested_questions": [
                "Top sản phẩm có nguy cơ cạn hàng cần nhập gấp?",
                "Tổng quan tồn kho và cảnh báo rủi ro hiện tại?",
            ],
            "last_listed_skus": prev_context or [],
            "structured_data": {"ml_flow_30d": ml_flow, "live_transactions": live.get("transactions")},
        }

    def _handle_stock_lookup(
        self,
        norm: str,
        sku: str | None,
        warehouse_id: str | None,
        explicit_limit: int | None = None,
        prev_context: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        lines: list[str] = []
        sources: list[str] = []
        structured: dict[str, Any] = {}

        if sku:
            alerts = self.repo.list_risk_alerts(sku_id=sku, warehouse_id=warehouse_id, limit=5)
            live_matches = self.repo.search_live_product(sku)
            resolved_name = (
                (live_matches[0].get("name") if live_matches else None)
                or self._get_product_names_map().get(sku.upper())
            )
            heading_sku = self._sku_with_name(sku, resolved_name)

            if alerts["items"]:
                sources.append("Cảnh báo rủi ro tồn kho")
                structured["ml_sku_status"] = alerts["items"]
                lines.append(f"Tình trạng tồn kho & dự báo — {heading_sku}")
                for it in alerts["items"]:
                    dos = f"{_fmt_dec(it['days_of_supply'])} ngày" if it["days_of_supply"] is not None else "∞"
                    order_val = float(it["recommended_order_qty"])
                    order_str = f"**+{_fmt_int(order_val)}**" if order_val > 0 else "0"
                    live_stock = (
                        live_matches[0]["quantity_on_hand"]
                        if live_matches and str(it.get("source_dataset") or "") == "wms_live"
                        else it["current_stock"]
                    )
                    lines.append(
                        f"- {_wh_label(it['warehouse_id'])} · {_risk_vi(it['risk_level'])} · "
                        f"Tồn: {_fmt_int(live_stock)} · Dự báo ({it['horizon_days']}n): {_fmt_int(it['total_forecast_demand'])} · "
                        f"DoS: {dos} · Gợi ý nhập: {order_str}"
                    )

            if live_matches:
                sources.append("Kho vận hành thực tế")
                structured["live_products"] = live_matches
                if not alerts["items"]:
                    lines.append(f"Thông tin tồn kho sản phẩm — {heading_sku}")
                else:
                    lines.append("")
                for p in live_matches:
                    lines.append(
                        f"Đối chiếu kho thực tế (public): {p['sku']} ({p['name']}) · "
                        f"Tồn: {_fmt_int(p['quantity_on_hand'])} · Tối thiểu: {_fmt_int(p['minimum_quantity'])} · Tồn an toàn: {_fmt_int(p['safety_stock'])}"
                    )

            if not lines:
                lines.append(f"Không tìm thấy mã {sku} trong dữ liệu kho Smart WH. Vui lòng kiểm tra lại mã hàng.")

            sku_ctx = _to_context_skus(alerts["items"]) if alerts["items"] else [
                {"sku_id": sku, "warehouse_id": warehouse_id or "MAIN_WMS"}
            ]
            return {
                "reply": "\n".join(lines),
                "in_scope": True,
                "intent": "STOCK_LOOKUP",
                "data_sources": sources or ["Dữ liệu tồn kho"],
                "suggested_questions": [
                    f"Đề xuất xử lý cho mã {sku}?",
                    f"Dự báo nhu cầu mã {sku} trong 14 ngày tới?",
                ],
                "last_listed_skus": sku_ctx,
                "structured_data": structured,
            }

        # Distinguish: (1) low-stock / out-of-stock query vs (2) warehouse inventory count / full list
        is_low_or_oos = _contains_any_phrase(
            norm, ("het hang", "ton kho thap", "ton thap", "ton kho it", "ton it", "sap het")
        )
        has_superlative = _contains_any_phrase(norm, ("thap nhat", "it nhat", "nhat"))

        has_live_method = hasattr(self.repo, "list_live_products_with_risk")

        # Validate explicit_limit against total active SKUs in warehouse
        if explicit_limit is not None:
            active_skus, total_skus, live_info = self._get_warehouse_sku_counts(warehouse_id)
            if active_skus > 0 and explicit_limit > active_skus:
                return self._build_exceeds_total_reply(
                    intent="STOCK_LOOKUP",
                    requested_limit=explicit_limit,
                    active_skus=active_skus,
                    total_skus=total_skus,
                    live_info=live_info,
                    warehouse_id=warehouse_id,
                    prev_context=prev_context or [],
                )

        if is_low_or_oos and has_live_method:
            if has_superlative:
                # "hết hàng hoặc tồn kho thấp nhất": at least 10 items when user didn't specify a limit
                target_limit = explicit_limit if explicit_limit is not None else 10
                live_data = self.repo.list_live_products_with_risk(only_at_risk=False, limit=None)
                all_items = live_data.get("items", [])
                oos_count = int(live_data.get("out_of_stock_products", 0))
                effective_limit = max(target_limit, oos_count) if explicit_limit is None else target_limit
                shown = all_items[:effective_limit]

                lines.append(f"Danh sách {len(shown)} sản phẩm hết hàng & tồn kho thấp nhất (Smart WH)")
                if live_data.get("available"):
                    lines.append(
                        f"- Tiêu chí: ưu tiên sản phẩm hết hàng (= 0: **{oos_count}** SKU) trước, sau đó sắp xếp tồn kho tăng dần."
                    )
                    if shown:
                        lines.append("")
                        lines.append("| # | SKU | Sản phẩm | Tồn | Tối thiểu | Tồn an toàn | Mức rủi ro | Gợi ý nhập |")
                        lines.append("|---|---|---|---|---|---|---|---|")
                        for idx, p in enumerate(shown, start=1):
                            sku_cell = f"**{p['sku']}**" if idx == 1 else p["sku"]
                            ord_val = float(p.get("recommended_order_qty", 0.0))
                            ord_cell = f"**+{_fmt_int(ord_val)}**" if ord_val > 0 else "0"
                            lines.append(
                                f"| {idx} | {sku_cell} | {p['name']} | {_fmt_int(p['quantity_on_hand'])} | "
                                f"{_fmt_int(p['minimum_quantity'])} | {_fmt_int(p['safety_stock'])} | "
                                f"{_risk_vi(p['risk_level'])} | {ord_cell} |"
                            )
                else:
                    lines.append("- Hiện chưa truy vấn được danh sách sản phẩm từ kho thực tế.")

                return {
                    "reply": "\n".join(lines),
                    "in_scope": True,
                    "intent": "STOCK_LOOKUP",
                    "data_sources": ["Kho vận hành thực tế", "Cảnh báo rủi ro tồn kho"],
                    "suggested_questions": [
                        f"Đề xuất xử lý cho {len(shown)} sản phẩm trên?" if shown else "Tổng quan tồn kho và cảnh báo rủi ro hiện tại?",
                        "Các sản phẩm nào đang hết hàng hoặc tồn kho thấp?",
                    ],
                    "last_listed_skus": _to_context_skus(shown),
                    "structured_data": {
                        "mode": "LOWEST_STOCK_TOP",
                        "returned_count": len(shown),
                        "out_of_stock_products": oos_count,
                        "items": shown,
                    },
                }

            # "hết hàng hoặc tồn kho thấp" (NO "nhất"): ALL OOS (=0) + ALL at-risk low stock ascending, EXCLUDING HEALTHY/OVERSTOCK
            live_data = self.repo.list_live_products_with_risk(
                only_at_risk=True,
                limit=explicit_limit,
            )
            shown = live_data.get("items", [])
            oos_count = sum(1 for p in shown if p["quantity_on_hand"] <= 0)
            low_risk_count = len(shown) - oos_count
            total_order = sum(float(p.get("recommended_order_qty", 0.0)) for p in shown)

            lines.append("Danh sách sản phẩm hết hàng & tồn kho thấp thuộc nhóm rủi ro (Smart WH)")
            if live_data.get("available"):
                lines.append(
                    f"- Hết hàng (= 0): **{oos_count}** SKU · Tồn thấp có rủi ro (thiếu hàng / dưới ngưỡng an toàn): {low_risk_count} SKU · "
                    f"Tổng cần theo dõi: {len(shown)} SKU"
                )
                lines.append(f"- Tổng gợi ý nhập bổ sung nhóm này: **{_fmt_int(total_order)}** đơn vị")
                if explicit_limit is not None and len(shown) < explicit_limit:
                    lines.append(
                        f"- Ghi chú: Hiện có {len(shown)} sản phẩm thỏa điều kiện hết hàng / tồn thấp rủi ro "
                        f"(trên tổng {live_data['active_products']} SKU hoạt động toàn kho), ít hơn mức yêu cầu {explicit_limit}. "
                        f"Hiển thị đầy đủ cả {len(shown)} sản phẩm thỏa điều kiện (không chèn thêm sản phẩm mức Ổn định / Tồn dư thừa)."
                    )
                if shown:
                    lines.append("")
                    lines.append("| # | SKU | Sản phẩm | Tồn | Tối thiểu | Tồn an toàn | Mức rủi ro | Gợi ý nhập |")
                    lines.append("|---|---|---|---|---|---|---|---|")
                    for idx, p in enumerate(shown, start=1):
                        sku_cell = f"**{p['sku']}**" if idx == 1 else p["sku"]
                        ord_val = float(p.get("recommended_order_qty", 0.0))
                        ord_cell = f"**+{_fmt_int(ord_val)}**" if ord_val > 0 else "0"
                        lines.append(
                            f"| {idx} | {sku_cell} | {p['name']} | {_fmt_int(p['quantity_on_hand'])} | "
                            f"{_fmt_int(p['minimum_quantity'])} | {_fmt_int(p['safety_stock'])} | "
                            f"{_risk_vi(p['risk_level'])} | {ord_cell} |"
                        )
                    lines.append("")
                    lines.append(
                        "Đối chiếu kho thực tế (public): Chỉ liệt kê SKU hết hàng và nhóm có rủi ro thiếu/cạn hàng, đã loại trừ các SKU ở mức Ổn định và Tồn dư thừa."
                    )
                else:
                    lines.append("- Hiện không có sản phẩm nào hết hàng hoặc tồn kho thấp thuộc nhóm rủi ro.")
            else:
                lines.append("- Hiện chưa truy vấn được danh sách sản phẩm từ kho thực tế.")

            return {
                "reply": "\n".join(lines),
                "in_scope": True,
                "intent": "STOCK_LOOKUP",
                "data_sources": ["Kho vận hành thực tế", "Cảnh báo rủi ro tồn kho"],
                "suggested_questions": [
                    f"Đề xuất xử lý cho {len(shown)} sản phẩm trên?" if shown else "Tổng quan tồn kho và cảnh báo rủi ro hiện tại?",
                    "Tổng quan tồn kho và cảnh báo rủi ro hiện tại?",
                ],
                "last_listed_skus": _to_context_skus(shown),
                "structured_data": {
                    "mode": "LOW_STOCK_AT_RISK_ALL",
                    "out_of_stock_products": oos_count,
                    "low_risk_products": low_risk_count,
                    "returned_count": len(shown),
                    "items": shown,
                },
            }

        # General inventory count / full product list in warehouse (NO hard cap at 5!)
        if has_live_method:
            live_data = self.repo.list_live_products_with_risk(
                only_at_risk=False,
                limit=explicit_limit,
            )
            shown = live_data.get("items", [])
            asks_warehouse_totals = explicit_limit is None or _contains_any_phrase(
                norm, ("so luong", "tong so", "tong ton", "bao nhieu", "hien co trong kho", "tong quan")
            )
            if live_data.get("available"):
                if asks_warehouse_totals:
                    lines.append("Số lượng & danh sách sản phẩm hiện có trong kho (Smart WH)")
                    lines.append(
                        f"- Tổng số SKU: **{live_data['total_products']}** (Đang hoạt động: {live_data['active_products']} · Ngừng hoạt động: {live_data['inactive_products']})"
                    )
                    lines.append(
                        f"- Tổng tồn kho: **{_fmt_int(live_data['total_stock_units'])}** đơn vị · "
                        f"Hết hàng (= 0): **{live_data['out_of_stock_products']}** SKU · "
                        f"Nhóm rủi ro thiếu/cạn hàng: {live_data['at_risk_count']} SKU"
                    )
                    if shown:
                        lines.append("")
                        lines.append(f"Danh sách đầy đủ ({len(shown)}/{live_data['total_products']} SKU, sắp xếp tồn tăng dần):")
                else:
                    lines.append(f"Danh sách {len(shown)} sản phẩm trong kho (Smart WH)")
                    lines.append("- Tiêu chí: sắp xếp tồn kho hiện tại tăng dần (ưu tiên sản phẩm tồn thấp / cần theo dõi trước).")
                    lines.append("")
                if shown:
                    lines.append("| # | SKU | Sản phẩm | Danh mục | Tồn | Tối thiểu | Tồn an toàn | Mức rủi ro |")
                    lines.append("|---|---|---|---|---|---|---|---|")
                    for idx, p in enumerate(shown, start=1):
                        sku_cell = f"**{p['sku']}**" if idx == 1 else p["sku"]
                        lines.append(
                            f"| {idx} | {sku_cell} | {p['name']} | {p['category']} | "
                            f"{_fmt_int(p['quantity_on_hand'])} | {_fmt_int(p['minimum_quantity'])} | "
                            f"{_fmt_int(p['safety_stock'])} | {_risk_vi(p['risk_level'])} |"
                        )
                    if asks_warehouse_totals:
                        lines.append("")
                        lines.append(
                            f"Đối chiếu kho thực tế (public): Hiển thị đầy đủ {len(shown)}/{live_data['total_products']} sản phẩm trong kho (cuộn bảng để xem toàn bộ)."
                        )
                return {
                    "reply": "\n".join(lines),
                    "in_scope": True,
                    "intent": "STOCK_LOOKUP",
                    "data_sources": ["Kho vận hành thực tế", "Cảnh báo rủi ro tồn kho"],
                    "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
                    "last_listed_skus": _to_context_skus(shown),
                    "structured_data": live_data,
                }

        # Fallback if live catalog helper is unavailable (e.g. minimal test stub)
        live = self.repo.get_live_wms_summary()
        ml_flow = self.repo.get_ml_flow_summary(warehouse_id=warehouse_id)
        sources.extend(["Kho vận hành thực tế", "Dữ liệu tồn kho"])
        structured = {"live_summary": live, "ml_flow_30d": ml_flow}

        lines.append("Tổng quan tồn kho hiện tại (Smart WH)")
        if live.get("available"):
            lines.append(
                f"- Kho thực tế (public): {live['active_products']}/{live['total_products']} SKU hoạt động · "
                f"Tổng tồn: **{_fmt_int(live['total_stock_units'])}** · Hết hàng (= 0): {live['out_of_stock_products']} SKU"
            )
            low_list = live.get("lowest_stock_products", [])
            if low_list:
                lines.append("")
                lines.append("Danh sách sản phẩm tồn thấp nhất trên kho thực tế:")
                lines.append("| # | SKU | Sản phẩm | Tồn hiện tại | Tối thiểu | Tồn an toàn |")
                lines.append("|---|---|---|---|---|---|")
                for idx, p in enumerate(low_list, start=1):
                    sku_cell = f"**{p['sku']}**" if idx == 1 else p["sku"]
                    lines.append(
                        f"| {idx} | {sku_cell} | {p['name']} | {_fmt_int(p['quantity_on_hand'])} | "
                        f"{_fmt_int(p['minimum_quantity'])} | {_fmt_int(p['safety_stock'])} |"
                    )
        lines.append("")
        lines.append(
            f"Dữ liệu phân tích tổng hợp: {ml_flow['series_count']} chuỗi SKU–Kho · Tổng tồn cuối kỳ: {_fmt_int(ml_flow['latest_closing_stock'])}."
        )

        fallback_low_list = live.get("lowest_stock_products", []) if live.get("available") else []
        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "STOCK_LOOKUP",
            "data_sources": sources or ["Dữ liệu tồn kho"],
            "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
            "last_listed_skus": _to_context_skus(fallback_low_list),
            "structured_data": structured,
        }

    def _handle_overview(self) -> dict[str, Any]:
        live = self.repo.get_live_wms_summary()
        alerts = self.repo.list_risk_alerts(source_dataset="wms_live", limit=DEFAULT_LIST_LIMIT)
        if not alerts.get("items"):
            alerts = self.repo.list_risk_alerts(limit=DEFAULT_LIST_LIMIT)
        summary = alerts.get("summary", {})
        items = alerts.get("items", [])

        crit = summary.get("CRITICAL_STOCKOUT", {}).get("count", 0)
        under = summary.get("UNDERSTOCK", {}).get("count", 0)
        over = summary.get("OVERSTOCK", {}).get("count", 0)
        total_order = sum(float(info.get("total_recommended_order_qty", 0.0)) for info in summary.values())

        lines = ["Tổng quan vận hành & rủi ro tồn kho (Smart WH)"]
        if summary:
            lines.append(
                f"- Rủi ro phân tích ({alerts['total']} chuỗi): Cạn hàng nghiêm trọng {crit} · Thiếu hàng {under} · Tồn dư thừa {over}"
            )
            lines.append(f"- Tổng gợi ý nhập bổ sung: **{_fmt_int(total_order)}** đơn vị")

        if items:
            lines.append("")
            lines.append("Ưu tiên xử lý ngay:")
            lines.append("| # | SKU | Sản phẩm | Kho | Mức rủi ro | Tồn | DoS | Gợi ý nhập |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for idx, it in enumerate(items, start=1):
                sku_cell = f"**{it['sku_id']}**" if idx == 1 else it["sku_id"]
                prod_name = it.get("product_name") or it.get("name") or self._product_name_for_sku(it["sku_id"])
                dos_cell = f"{_fmt_dec(it['days_of_supply'])}n" if it["days_of_supply"] is not None else "∞"
                order_val = float(it["recommended_order_qty"])
                order_cell = f"**+{_fmt_int(order_val)}**" if order_val > 0 else "0"
                lines.append(
                    f"| {idx} | {sku_cell} | {prod_name} | {_wh_label(it['warehouse_id'])} | {_risk_vi(it['risk_level'])} | "
                    f"{_fmt_int(it['current_stock'])} | {dos_cell} | {order_cell} |"
                )

        if live.get("available"):
            lines.append("")
            lines.append(
                f"Đối chiếu kho thực tế (public): {live['active_products']} SKU hoạt động · "
                f"Tổng tồn {_fmt_int(live['total_stock_units'])} · Hết hàng {live['out_of_stock_products']} SKU."
            )

        return {
            "reply": "\n".join(lines),
            "in_scope": True,
            "intent": "WH_OVERVIEW",
            "data_sources": ["Cảnh báo rủi ro tồn kho", "Kho vận hành thực tế"],
            "suggested_questions": DEFAULT_SUGGESTED_QUESTIONS,
            "last_listed_skus": _to_context_skus(items),
            "structured_data": {"live": live, "alert_summary": summary},
        }
