"""Receipt / Invoice / Order image OCR & Vision extraction + SMARTWH catalog cross-check.

Supports:
1. Gemini Vision REST API automatically when `GEMINI_API_KEY` is configured in environment.
2. Local Windows WinRT OCR (`Windows.Media.Ocr.OcrEngine`) out-of-the-box with zero API keys.
3. Deterministic text parsing + Vietnamese diacritic-insensitive product/SKU matching.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

VN_TZ = timezone(timedelta(hours=7))

SKU_CANDIDATE_RE = re.compile(
    r"\b(SW\s*-\s*[A-Z0-9]{2,14}\s*-\s*\d{2,5}|P\d{4}|SKU\s*[-_]\s*[A-Z0-9]{2,10}|WW\d{3,6}|FOODS_\d_\d{3}|FAV_\d{4,7}|[A-Z]{3,12})\b",
    re.IGNORECASE,
)

INVOICE_DATETIME_PATTERNS = (
    # "16/12/2026 13:45:20" or "16-12-2026 13:45"
    re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?)\b"),
    # "13:45 16/12/2026" or "13:45 - 16/12/2026"
    re.compile(r"\b(\d{1,2}:\d{2}(?::\d{2})?\s*[-,]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b"),
    # ISO "2026-12-16 13:45"
    re.compile(r"\b(20\d{2}[/-]\d{1,2}[/-]\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?)\b"),
    # Date-only labeled: "Ngay in: 16/12/2026"
    re.compile(
        r"(?:ngay\s*(?:in|lap|tao|chung\s*tu|hoa\s*don|xuat|nhap)|thoi\s*gian|date|time)\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}(?:\s+\d{1,2}:\d{2})?)",
        re.IGNORECASE,
    ),
)

HEADER_NOISE_PHRASES = (
    "hoa don",
    "bien lai",
    "phieu",
    "don hang",
    "tong cong",
    "thanh tien",
    "tam tinh",
    "chiet khau",
    "thue",
    "vat",
    "khach hang",
    "nha cung cap",
    "nguoi lap",
    "thu ngan",
    "dia chi",
    "dien thoai",
    "hotline",
    "cam on",
    "ngay in",
    "ngay lap",
    "thoi gian",
    "stt",
    "don gia",
    "so luong",
    "ten san pham",
    "ma hang",
)

STOP_TOKENS = {
    "va",
    "cua",
    "cho",
    "cac",
    "loai",
    "mau",
    "san",
    "pham",
    "hang",
    "cai",
    "hop",
    "chai",
    "goi",
    "chiec",
    "bo",
    "thung",
    "don",
    "vi",
    "sl",
    "so",
    "luong",
}


def normalize_vi(text: str) -> str:
    lowered = str(text or "").lower().strip()
    nfkd = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    stripped = stripped.replace("đ", "d")
    return re.sub(r"\s+", " ", stripped)


def format_timestamp_vn(value: Any) -> str:
    """Format DB timestamp or ISO string into clean Vietnam time (HH:mm dd/MM/yyyy)."""
    if value is None or str(value).strip() == "":
        return "Chưa có dữ liệu nhập kho"
    if isinstance(value, datetime):
        dt = value
    else:
        raw = str(value).strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return str(value)
    if dt.tzinfo is not None:
        dt = dt.astimezone(VN_TZ)
    return dt.strftime("%H:%M %d/%m/%Y")


def decode_data_url_bytes(data_url: str) -> tuple[bytes, str] | None:
    """Decode `data:image/...;base64,...` into (raw_bytes, mime_type)."""
    if not data_url or not data_url.startswith("data:"):
        return None
    header, _, b64 = data_url.partition(",")
    if not b64:
        return None
    mime_match = re.match(r"data:([^;]+);base64", header, re.IGNORECASE)
    mime_type = mime_match.group(1) if mime_match else "image/jpeg"
    try:
        return base64.b64decode(b64), mime_type
    except Exception:
        return None


def _run_windows_winrt_ocr(image_bytes: bytes, suffix: str = ".png") -> str:
    """Run local Windows WinRT OcrEngine via PowerShell (zero external API keys, <400ms)."""
    if os.name != "nt":
        return ""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(image_bytes)
            tmp_path = Path(f.name)

        ps_script = r"""
param([string]$ImgPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

$file = Await-WinRT ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ImgPath)) ([Windows.Storage.StorageFile])
$stream = Await-WinRT ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $ocr) {
    $lang = New-Object Windows.Globalization.Language('en-US')
    $ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
}
$result = Await-WinRT ($ocr.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$words = @()
foreach ($ln in $result.Lines) {
    foreach ($w in $ln.Words) {
        $words += [PSCustomObject]@{
            Text = $w.Text
            X = [double]$w.BoundingRect.X
            Y = [double]$w.BoundingRect.Y
            H = [double]$w.BoundingRect.Height
            MidY = [double]$w.BoundingRect.Y + ([double]$w.BoundingRect.Height / 2.0)
        }
    }
}
$sorted = $words | Sort-Object MidY, X
$rows = @()
foreach ($w in $sorted) {
    $placed = $false
    foreach ($r in $rows) {
        $tol = [Math]::Max(10.0, $r.AvgH * 0.65)
        if ([Math]::Abs($w.MidY - $r.AvgY) -le $tol) {
            $r.Words.Add($w)
            $r.AvgY = (($r.AvgY * ($r.Words.Count - 1)) + $w.MidY) / $r.Words.Count
            $placed = $true
            break
        }
    }
    if (-not $placed) {
        $list = New-Object System.Collections.Generic.List[object]
        $list.Add($w)
        $rows += [PSCustomObject]@{ AvgY = $w.MidY; AvgH = $w.H; Words = $list }
    }
}
$outLines = foreach ($r in ($rows | Sort-Object AvgY)) {
    (($r.Words | Sort-Object X) | ForEach-Object { $_.Text }) -join ' '
}
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Output ($outLines -join "`n")
"""
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                ps_script,
                "-Args",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        # Note: -Command with param() passes script via -File cleanly; fallback if empty
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()

        # Run via temporary .ps1 script to pass $ImgPath reliably
        ps_file = tmp_path.with_suffix(".ps1")
        try:
            ps_file.write_text(ps_script, encoding="utf-8")
            proc2 = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(ps_file),
                    "-ImgPath",
                    str(tmp_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if proc2.returncode == 0:
                return proc2.stdout.strip()
        finally:
            if ps_file.exists():
                ps_file.unlink(missing_ok=True)
        return ""
    except Exception:
        return ""
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _run_gemini_vision_receipt(image_bytes: bytes, mime_type: str) -> dict[str, Any] | None:
    """Optional Gemini Vision extraction when GEMINI_API_KEY is configured in environment."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash").strip()
    prompt = (
        "Bạn là hệ thống đọc hóa đơn/đơn hàng/biên lai kho Smart WH. "
        "Hãy trích xuất JSON thuần (không markdown) theo schema: "
        '{"invoice_time": string|null, "items": [{"sku_hint": string|null, "raw_name": string, "receipt_qty": number|null}]}. '
        "Nếu ảnh không có thời gian in hóa đơn thì để invoice_time=null. "
        "Chỉ trích xuất các dòng sản phẩm thực sự xuất hiện trên ảnh."
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        resp = httpx.post(url, json=payload, timeout=20.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        text_out = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text_out)
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            return parsed
    except Exception:
        return None
    return None


def extract_invoice_time(raw_text: str) -> str | None:
    """Extract invoice print / document creation timestamp from receipt text."""
    if not raw_text:
        return None
    # Prefer lines explicitly mentioning print/invoice/time keywords
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    prioritized = [
        ln
        for ln in lines
        if any(
            kw in normalize_vi(ln)
            for kw in ("ngay in", "ngay lap", "thoi gian", "in luc", "hoa don", "ngay:", "date", "time")
        )
    ]
    for pool in (prioritized, lines):
        for ln in pool:
            for pat in INVOICE_DATETIME_PATTERNS:
                m = pat.search(ln)
                if m:
                    return m.group(1).strip()
    return None


def _extract_qty_from_line(line: str, matched_sku: str | None = None) -> int | None:
    """Extract receipt quantity from a single OCR line while avoiding SKU digits and prices."""
    cleaned = line
    if matched_sku:
        cleaned = re.sub(re.escape(matched_sku), " ", cleaned, flags=re.IGNORECASE)
    # Remove date/time tokens
    cleaned = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", " ", cleaned)
    cleaned = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", cleaned)

    # 1. Explicit quantity markers: "SL: 15", "x 12", "12 cái/hộp/chai/đv/sp"
    explicit_patterns = (
        r"\b(?:sl|qty|so\s*luong)\s*[:=\-]?\s*(\d{1,4})\b",
        r"(?:^|\s)[x×]\s*(\d{1,4})\b",
        r"\b(\d{1,4})\s*[x×](?:\s|$)",
        r"\b(\d{1,4})\s*(?:cai|hop|chai|goi|chiec|bo|thung|dv|don\s*vi|sp|pcs|unit)\b",
    )
    norm_cleaned = normalize_vi(cleaned)
    for pat in explicit_patterns:
        m = re.search(pat, norm_cleaned)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 9999:
                return val

    # 2. Remove formatted money values (e.g., 150,000 or 25.000 or 50000đ) and leading row index ("1.")
    no_money = re.sub(r"\b\d{1,3}(?:[.,]\d{3})+\b", " ", cleaned)
    no_money = re.sub(r"\b\d{5,}\b", " ", no_money)
    no_money = re.sub(r"^\s*\d{1,2}\s*[.)]\s*", "", no_money)

    nums = [int(n) for n in re.findall(r"\b(\d{1,4})\b", no_money)]
    # Filter out small model numbers if followed by another quantity (take the last reasonable count)
    valid = [n for n in nums if 1 <= n <= 5000]
    if valid:
        return valid[-1]
    return None


def _match_catalog_product(
    line: str,
    catalog: list[dict[str, Any]],
    sku_index: dict[str, dict[str, Any]],
    name_tokens_index: list[tuple[dict[str, Any], set[str], str]],
) -> tuple[dict[str, Any] | None, str | None]:
    """Match an OCR line against real SMARTWH products by SKU (exact/normalized) or fuzzy Vietnamese name."""
    # 1. Check SKU candidates in line (tolerant of OCR spaces around hyphens)
    compact_upper = re.sub(r"\s*-\s*", "-", line.upper())
    for m in SKU_CANDIDATE_RE.finditer(compact_upper):
        cand = re.sub(r"\s+", "", m.group(1)).upper()
        if cand in sku_index:
            return sku_index[cand], cand
        # Tolerate OCR O/0 confusion in digits at the tail of SW-... codes
        fixed_o = re.sub(r"(?<=-)([O0-9]+)$", lambda mm: mm.group(1).replace("O", "0"), cand)
        if fixed_o in sku_index:
            return sku_index[fixed_o], fixed_o

    # 2. Check exact/substring SKU from catalog (catches codes like AAAAAAAAAAA, KKK, WW2123)
    norm_line = normalize_vi(line)
    for sku_upper, prod in sku_index.items():
        if len(sku_upper) >= 3 and re.search(rf"(?<!\w){re.escape(sku_upper.lower())}(?!\w)", norm_line):
            return prod, prod["sku"]

    # 3. Fuzzy Vietnamese token matching against product names
    line_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]{2,}", norm_line)
        if tok not in STOP_TOKENS
    }
    if not line_tokens:
        return None, None

    best_prod: dict[str, Any] | None = None
    best_score = 0.0
    for prod, prod_tokens, prod_norm_name in name_tokens_index:
        if not prod_tokens:
            continue
        if len(prod_norm_name) >= 5 and prod_norm_name in norm_line:
            return prod, prod["sku"]
        overlap = line_tokens & prod_tokens
        if not overlap:
            continue
        # Require at least 2 meaningful overlapping tokens OR full coverage of short product name
        coverage = len(overlap) / len(prod_tokens)
        if len(overlap) >= 2 or (len(prod_tokens) == 1 and coverage == 1.0):
            # Bonus if numeric variant token (e.g. "04", "1355") matches
            num_tokens_prod = {t for t in prod_tokens if t.isdigit()}
            num_bonus = 0.25 if (num_tokens_prod and (num_tokens_prod & line_tokens)) else 0.0
            num_penalty = -0.35 if (num_tokens_prod and not (num_tokens_prod & line_tokens)) else 0.0
            score = coverage + 0.1 * len(overlap) + num_bonus + num_penalty
            if score > best_score and score >= 0.55:
                best_score = score
                best_prod = prod

    if best_prod is not None:
        return best_prod, best_prod["sku"]
    return None, None


def parse_receipt_text_against_catalog(
    *,
    ocr_text: str,
    catalog_products: list[dict[str, Any]],
    structured_vision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse OCR/Vision output and cross-check every item against real SMARTWH catalog."""
    sku_index = {str(p["sku"]).upper(): p for p in catalog_products}
    name_tokens_index: list[tuple[dict[str, Any], set[str], str]] = []
    for p in catalog_products:
        norm_name = normalize_vi(str(p.get("name") or ""))
        tokens = {t for t in re.findall(r"[a-z0-9]{2,}", norm_name) if t not in STOP_TOKENS}
        name_tokens_index.append((p, tokens, norm_name))

    invoice_time: str | None = None
    extracted_items: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    if structured_vision:
        inv = structured_vision.get("invoice_time")
        invoice_time = str(inv).strip() if inv else None
        for row in structured_vision.get("items", []):
            raw_name = str(row.get("raw_name") or "").strip()
            sku_hint = str(row.get("sku_hint") or "").strip()
            qty = row.get("receipt_qty")
            probe = f"{sku_hint} {raw_name}".strip()
            prod, matched_sku = _match_catalog_product(probe, catalog_products, sku_index, name_tokens_index)
            key = (matched_sku or raw_name).upper()
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            extracted_items.append(
                {
                    "matched": prod is not None,
                    "sku_id": prod["sku"] if prod else (sku_hint or "—"),
                    "product_name": prod["name"] if prod else (raw_name or sku_hint or "Không rõ tên"),
                    "raw_label": raw_name or sku_hint,
                    "receipt_qty": int(round(float(qty))) if qty is not None else None,
                    "current_stock": int(prod["quantity_on_hand"]) if prod else None,
                    "last_inbound_at": format_timestamp_vn(prod.get("last_inbound_at")) if prod else "Chưa khớp kho",
                    "status": prod.get("status") if prod else "UNMATCHED",
                }
            )

    if not extracted_items and ocr_text:
        invoice_time = invoice_time or extract_invoice_time(ocr_text)
        for raw_line in ocr_text.splitlines():
            line = raw_line.strip()
            if len(line) < 3:
                continue
            norm_ln = normalize_vi(line)
            if any(h in norm_ln for h in HEADER_NOISE_PHRASES) and not any(
                sku.lower() in norm_ln for sku in sku_index
            ):
                continue

            prod, matched_sku = _match_catalog_product(line, catalog_products, sku_index, name_tokens_index)
            if prod is not None:
                qty = _extract_qty_from_line(line, matched_sku=matched_sku)
                key = prod["sku"].upper()
                if key in seen_keys:
                    # Aggregate quantity if same SKU appears twice on receipt
                    for existing in extracted_items:
                        if existing["sku_id"].upper() == key and qty is not None:
                            existing["receipt_qty"] = (existing["receipt_qty"] or 0) + qty
                    continue
                seen_keys.add(key)
                extracted_items.append(
                    {
                        "matched": True,
                        "sku_id": prod["sku"],
                        "product_name": prod["name"],
                        "raw_label": line,
                        "receipt_qty": qty,
                        "current_stock": int(prod["quantity_on_hand"]),
                        "last_inbound_at": format_timestamp_vn(prod.get("last_inbound_at")),
                        "status": prod.get("status") or "ACTIVE",
                    }
                )
            else:
                # Detect unmatched line-item rows like "1. Bút bi Thiên Long  SL: 20" or "SP mới x 5"
                qty_hint = re.search(
                    r"(?:\b(?:sl|qty)\s*[:=\-]?\s*(\d{1,4})\b|(?:^|\s)[x×]\s*(\d{1,4})\b|\b(\d{1,4})\s*(?:cai|hop|chai|goi|chiec|bo|thung|dv|sp)\b)",
                    norm_ln,
                )
                if qty_hint and re.search(r"[a-z]{3,}", norm_ln):
                    qty_val = int(next(g for g in qty_hint.groups() if g is not None))
                    clean_name = re.sub(r"^\s*\d{1,2}\s*[.)]\s*", "", line)
                    clean_name = re.sub(r"\b(?:SL|QTY|sl|qty)\s*[:=\-]?\s*\d+.*$", "", clean_name).strip(" -·:")
                    key = normalize_vi(clean_name).upper()
                    if clean_name and key not in seen_keys:
                        seen_keys.add(key)
                        extracted_items.append(
                            {
                                "matched": False,
                                "sku_id": "Chưa khớp mã",
                                "product_name": clean_name,
                                "raw_label": line,
                                "receipt_qty": qty_val,
                                "current_stock": None,
                                "last_inbound_at": "Chưa có dữ liệu",
                                "status": "UNMATCHED",
                            }
                        )

    return {
        "invoice_time": invoice_time or "Không hiển thị trên ảnh",
        "ocr_text": ocr_text,
        "items": extracted_items,
        "matched_count": sum(1 for it in extracted_items if it["matched"]),
        "total_count": len(extracted_items),
    }


def _run_tesseract_ocr(image_bytes: bytes, suffix: str = ".png") -> str:
    """Run local open-source Tesseract OCR (Linux/macOS/Docker fallback when GEMINI_API_KEY is unset)."""
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        return ""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(image_bytes)
            tmp_path = Path(f.name)

        for lang in ("vie+eng", "eng"):
            proc = subprocess.run(
                [tesseract_bin, str(tmp_path), "stdout", "-l", lang, "--psm", "6"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        return ""
    except Exception:
        return ""
    finally:
        if tmp_path:
            tmp_path.unlink(missing_ok=True)


def analyze_receipt_images(
    *,
    images: list[dict[str, Any]],
    catalog_products: list[dict[str, Any]],
    caption: str = "",
) -> dict[str, Any]:
    """Run Vision/OCR across attached receipt images and cross-check with SMARTWH catalog."""
    ocr_chunks: list[str] = []
    vision_result: dict[str, Any] | None = None
    engine_used = "none"

    for img in images:
        data_url = img.get("data_url")
        decoded = decode_data_url_bytes(str(data_url or ""))
        if not decoded:
            continue
        raw_bytes, mime_type = decoded

        # 1. Try Gemini Vision if configured
        vis = _run_gemini_vision_receipt(raw_bytes, mime_type)
        if vis and vis.get("items"):
            vision_result = vis
            engine_used = "gemini_vision"
            continue

        ext = ".png" if "png" in mime_type.lower() else ".jpg"

        # 2. Fallback to local Windows WinRT OCR on Windows hosts
        txt = _run_windows_winrt_ocr(raw_bytes, suffix=ext)
        if txt:
            ocr_chunks.append(txt)
            engine_used = "windows_winrt_ocr"
            continue

        # 3. Fallback to open-source Tesseract OCR on Linux / Docker / macOS hosts
        txt_tess = _run_tesseract_ocr(raw_bytes, suffix=ext)
        if txt_tess:
            ocr_chunks.append(txt_tess)
            engine_used = "tesseract_ocr"

    # Also allow user caption to supply text hints if OCR yielded partial text
    combined_ocr = "\n".join(ocr_chunks).strip()
    if caption and not combined_ocr and not vision_result:
        combined_ocr = caption

    parsed = parse_receipt_text_against_catalog(
        ocr_text=combined_ocr,
        catalog_products=catalog_products,
        structured_vision=vision_result,
    )
    parsed["ocr_engine"] = engine_used
    return parsed
