"""
Module tiền xử lý văn bản tiếng Việt & Mã hóa từ vựng sang số nguyên 1..n
=========================================================================
- Đọc tất cả file `.csv` trong `data/` có cột `text`, `label`; loại dòng rỗng và bỏ trùng `text`.
- Chuẩn hóa tiếng Việt: chữ thường, chuẩn hóa từ viết tắt phổ biến (`ko/k/kh -> không`,
  `sp -> sản_phẩm`, `ship -> giao_hàng`, `ok/oke -> tốt`, `rep -> phản_hồi`, `đc/dc -> được`),
  loại bỏ ký tự đặc biệt, chữ số và stopword.
- KHÔNG dùng danh sách từ khóa cố định: giữ toàn bộ từ vựng hợp lệ (hỗ trợ `min_token_freq`
  mặc định `1` hoặc `2` để lọc nhiễu từ chỉ xuất hiện 1 lần nếu cần).
- Gắn thêm `SENT_POS` (`label=1`) / `SENT_NONPOS` (`label=0`), chỉ giữ basket có ít nhất
  2 item nội dung, và ánh xạ `item -> int (1..n)` qua `item_to_id`, `id_to_item`.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd


ABBREVIATION_MAP: Dict[str, str] = {
    "ko": "không",
    "k": "không",
    "kh": "không",
    "kg": "không",
    "hok": "không",
    "khong": "không",
    "sp": "sản_phẩm",
    "spham": "sản_phẩm",
    "san_pham": "sản_phẩm",
    "ship": "giao_hàng",
    "shiper": "shipper",
    "ok": "tốt",
    "oke": "tốt",
    "oki": "tốt",
    "okela": "tốt",
    "rep": "phản_hồi",
    "ib": "nhắn_tin",
    "đc": "được",
    "dc": "được",
    "duoc": "được",
    "mn": "mọi_người",
    "mik": "mình",
    "mk": "mình",
    "vs": "với",
    "cx": "cũng",
    "bt": "bình_thường",
    "bth": "bình_thường",
    "qte": "quốc_tế",
    "sz": "size",
    "nv": "nhân_viên",
    "auth": "chính_hãng",
    "fake": "hàng_giả",
}

VIETNAMESE_STOPWORDS = frozenset(
    {
        "và", "là", "thì", "mà", "của", "cho", "ở", "này", "kia", "đó", "đây",
        "các", "những", "một", "với", "trong", "ngoài", "trên", "dưới", "từ",
        "đến", "khi", "như", "để", "vì", "do", "bởi", "hay", "hoặc", "nếu",
        "nhưng", "rồi", "ạ", "nhé", "nha", "ơi", "nhỉ", "vậy", "thế", "cái",
        "con", "chiếc", "ấy", "nó", "mình", "tôi", "em", "anh", "chị", "bạn",
    }
)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
DIGIT_RE = re.compile(r"\d+")
SPECIAL_CHAR_RE = re.compile(r"[^a-zA-ZÀ-ỹ_\s]")
TOKEN_RE = re.compile(r"[a-zA-ZÀ-ỹ_]+")
REPEATED_NOISE_RE = re.compile(
    r"^(?:aa+|bb+|cc+|dd+|ee+|gg+|hh+|kk+|ll+|mm+|nn+|oo+|pp+|qq+|rr+|ss+|tt+|uu+|vv+|ww+|xx+|yy+|zz+)$"
)


class CustomItemHashTable:
    """
    Bảng băm Open-Addressing (FNV-1a 64-bit + Linear Probing) ánh xạ chuỗi item -> ID nguyên 1..n
    theo đúng lý thuyết biểu diễn dữ liệu Market-Basket (MMDS Mục 6.2.1).
    """

    def __init__(self, initial_capacity: int = 1024, max_load_factor: float = 0.60) -> None:
        cap = 1
        while cap < initial_capacity:
            cap <<= 1
        self._capacity: int = cap
        self._max_load: float = max_load_factor
        self._keys: List[Optional[str]] = [None] * self._capacity
        self._values: List[int] = [0] * self._capacity
        self._id_to_item_list: List[str] = [""]  # index 0 bỏ trống; hợp lệ 1..n
        self._size: int = 0

    @staticmethod
    def _fnv1a_hash(text: str) -> int:
        h = 14695981039346656037
        for b in text.encode("utf-8"):
            h ^= b
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        return h

    @property
    def size(self) -> int:
        return self._size

    def _resize(self) -> None:
        old_keys = self._keys
        old_vals = self._values
        self._capacity <<= 1
        self._keys = [None] * self._capacity
        self._values = [0] * self._capacity
        mask = self._capacity - 1
        for k, v in zip(old_keys, old_vals):
            if k is not None:
                idx = self._fnv1a_hash(k) & mask
                while self._keys[idx] is not None:
                    idx = (idx + 1) & mask
                self._keys[idx] = k
                self._values[idx] = v

    def get_or_insert(self, item: str) -> int:
        if (self._size + 1) > int(self._capacity * self._max_load):
            self._resize()
        mask = self._capacity - 1
        idx = self._fnv1a_hash(item) & mask
        while True:
            existing = self._keys[idx]
            if existing is None:
                self._size += 1
                new_id = self._size
                self._keys[idx] = item
                self._values[idx] = new_id
                self._id_to_item_list.append(item)
                return new_id
            if existing == item:
                return self._values[idx]
            idx = (idx + 1) & mask

    def decode(self, item_id: int) -> str:
        if 1 <= item_id <= self._size:
            return self._id_to_item_list[item_id]
        raise IndexError(f"Item ID {item_id} nằm ngoài phạm vi 1..{self._size}")

    def decode_itemset(self, itemset: Sequence[int]) -> Tuple[str, ...]:
        return tuple(self._id_to_item_list[i] for i in itemset)

    def build_mappings(self) -> Tuple[Dict[str, int], Dict[int, str]]:
        item_to_id = {self._id_to_item_list[i]: i for i in range(1, self._size + 1)}
        id_to_item = {i: self._id_to_item_list[i] for i in range(1, self._size + 1)}
        return item_to_id, id_to_item


@dataclass
class PreprocessResult:
    baskets: List[Tuple[int, ...]]
    basket_labels: List[int]
    item_to_id: Dict[str, int]
    id_to_item: Dict[int, str]
    hash_table: CustomItemHashTable
    vocab_size: int
    loaded_files: List[str]
    min_token_freq: int
    raw_row_count: int
    duplicate_removed_count: int
    short_basket_removed_count: int
    final_basket_count: int
    item_frequencies: Dict[int, int] = field(default_factory=dict)
    preprocess_time_ms: float = 0.0


def normalize_and_tokenize_vi(text: str) -> List[str]:
    """Chuẩn hóa tiếng Việt, mở rộng viết tắt phổ biến, lọc ký tự đặc biệt/số/stopword."""
    s = unicodedata.normalize("NFC", str(text).strip().lower())
    s = URL_RE.sub(" ", s)
    s = DIGIT_RE.sub(" ", s)
    s = SPECIAL_CHAR_RE.sub(" ", s)

    tokens: List[str] = []
    for raw_tok in TOKEN_RE.findall(s):
        tok = raw_tok.strip("_")
        if not tok:
            continue
        tok = ABBREVIATION_MAP.get(tok, tok)
        if len(tok) <= 1 or REPEATED_NOISE_RE.match(tok) or tok in VIETNAMESE_STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def _read_valid_csv(csv_path: Path) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception:
        return None

    rename_map = {}
    if "txt" in df.columns and "text" not in df.columns:
        rename_map["txt"] = "text"
    if "lbl" in df.columns and "label" not in df.columns:
        rename_map["lbl"] = "label"
    if rename_map:
        df = df.rename(columns=rename_map)

    if "text" not in df.columns or "label" not in df.columns:
        return None
    return df[["text", "label"]].copy()


def load_and_preprocess_shopee(
    data_dir: str | Path,
    min_token_freq: int = 1,
    min_content_items: int = 2,
) -> PreprocessResult:
    """
    Đọc toàn bộ file `.csv` hợp lệ trong `data/`, làm sạch, bỏ trùng `text`,
    giữ toàn bộ từ vựng hợp lệ (lọc `df >= min_token_freq`), chỉ giữ giỏ có ít nhất
    `min_content_items` (mặc định 2) từ nội dung, gắn `SENT_POS`/`SENT_NONPOS` và ánh xạ `1..n`.
    """
    t0 = time.perf_counter()
    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {base}")

    priority = {"train.csv": 0, "val.csv": 1, "v3_sentences_pseudo.csv": 2}
    csv_files = sorted(
        [p for p in base.glob("*.csv") if p.name.lower() != "sample_mock.csv"],
        key=lambda p: (priority.get(p.name.lower(), 99), p.name.lower()),
    )

    frames: List[pd.DataFrame] = []
    loaded_files: List[str] = []
    for p in csv_files:
        df_part = _read_valid_csv(p)
        if df_part is not None and not df_part.empty:
            frames.append(df_part)
            loaded_files.append(p.name)

    if not frames:
        raise FileNotFoundError(f"Không tìm thấy file CSV hợp lệ có cột 'text' và 'label' trong {base}")

    df_all = pd.concat(frames, ignore_index=True)
    raw_row_count = len(df_all)

    # Loại dòng rỗng và bỏ trùng theo text
    df_all = df_all.dropna(subset=["text", "label"]).copy()
    df_all["text_norm"] = (
        df_all["text"]
        .astype(str)
        .map(lambda x: re.sub(r"\s+", " ", unicodedata.normalize("NFC", x.strip().lower())))
    )
    df_all = df_all[df_all["text_norm"] != ""].copy()
    df_all["label"] = pd.to_numeric(df_all["label"], errors="coerce")
    df_all = df_all.dropna(subset=["label"]).copy()
    df_all["label"] = df_all["label"].astype(int)

    before_dedup = len(df_all)
    df_all = df_all.drop_duplicates(subset=["text_norm"], keep="first").reset_index(drop=True)
    duplicate_removed_count = before_dedup - len(df_all)

    # Tách từ cho từng review
    tokenized_docs: List[Tuple[set[str], int]] = []
    doc_freq: Counter[str] = Counter()
    for row in df_all.itertuples(index=False):
        toks = set(normalize_and_tokenize_vi(row.text_norm))
        lbl = 1 if int(row.label) == 1 else 0
        tokenized_docs.append((toks, lbl))
        if min_token_freq > 1:
            doc_freq.update(toks)

    hash_table = CustomItemHashTable(initial_capacity=4096)
    baskets: List[Tuple[int, ...]] = []
    basket_labels: List[int] = []
    item_frequencies: Dict[int, int] = {}
    short_removed = 0

    for content_tokens, lbl in tokenized_docs:
        if min_token_freq > 1:
            content_tokens = {t for t in content_tokens if doc_freq[t] >= min_token_freq}
        if len(content_tokens) < min_content_items:
            short_removed += 1
            continue

        sent_item = "SENT_POS" if lbl == 1 else "SENT_NONPOS"
        full_basket_tokens = content_tokens | {sent_item}
        encoded = tuple(sorted(hash_table.get_or_insert(tok) for tok in full_basket_tokens))
        baskets.append(encoded)
        basket_labels.append(lbl)
        for item_id in encoded:
            item_frequencies[item_id] = item_frequencies.get(item_id, 0) + 1

    item_to_id, id_to_item = hash_table.build_mappings()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PreprocessResult(
        baskets=baskets,
        basket_labels=basket_labels,
        item_to_id=item_to_id,
        id_to_item=id_to_item,
        hash_table=hash_table,
        vocab_size=hash_table.size,
        loaded_files=loaded_files,
        min_token_freq=min_token_freq,
        raw_row_count=raw_row_count,
        duplicate_removed_count=duplicate_removed_count,
        short_basket_removed_count=short_removed,
        final_basket_count=len(baskets),
        item_frequencies=item_frequencies,
        preprocess_time_ms=elapsed_ms,
    )
