"""
Thuật toán PCY (Park-Chen-Yu, 2-Pass) bằng Python thuần
=======================================================
Ánh xạ lý thuyết MMDS Chương 6 (Mục 6.3.1):
- Pass 1: Đếm tần suất từng item đơn lẻ (1..n), đồng thời băm mọi cặp {i, j} trong từng
  basket vào mảng `num_buckets` thùng đếm (4 bytes/bucket).
- Giữa 2 Pass: Lọc tập mục đơn phổ biến L_1; nén mảng bucket thành vector bit `CompactBitmap`
  (đúng 1 bit/bucket = ceil(num_buckets / 8) bytes, giải phóng 31/32 dung lượng bảng băm).
- Pass 2: Chỉ đếm bằng Triples những cặp ứng viên {i, j} thỏa mãn ĐỒNG THỜI 2 điều kiện:
    (1) i thuộc L_1 và j thuộc L_1
    (2) Bitmap[h(i, j)] == 1 (cặp rơi vào frequent bucket)
- Kiểm chứng Quy tắc 2/3 của PCY: Vì Pass 2 của PCY phải lưu cặp ứng viên bằng Triples
  (12 bytes/cặp) thay vì Ma trận Tam giác nén của A-Priori (4 bytes/cặp trên C(|L_1|, 2)),
  PCY chỉ thực sự tiết kiệm bộ nhớ Pass 2 hơn Ma trận Tam giác nén khi cắt tỉa được >= 2/3
  (tức >= 66.67%) không gian cặp C(|L_1|, 2).
"""

from __future__ import annotations

import time
from array import array
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


PRIME_MOD = 2147483647  # Số nguyên tố Mersenne 2^31 - 1


class CompactBitmap:
    """Vector bit nén thực sự (1 bit / bucket) lưu trên `bytearray`."""

    __slots__ = ("num_bits", "_buf", "ones_count")

    def __init__(self, num_bits: int) -> None:
        self.num_bits: int = num_bits
        self._buf: bytearray = bytearray((num_bits + 7) >> 3)
        self.ones_count: int = 0

    def set_bit(self, idx: int) -> None:
        byte_pos = idx >> 3
        mask = 1 << (idx & 7)
        if not (self._buf[byte_pos] & mask):
            self._buf[byte_pos] |= mask
            self.ones_count += 1

    def get_bit(self, idx: int) -> bool:
        return bool(self._buf[idx >> 3] & (1 << (idx & 7)))

    @property
    def byte_size(self) -> int:
        return len(self._buf)

    @property
    def frequent_ratio(self) -> float:
        return self.ones_count / self.num_bits if self.num_bits > 0 else 0.0


def hash_pair(i: int, j: int, num_buckets: int) -> int:
    """Hàm băm cặp phổ quát cho 1 <= i < j <= n."""
    return ((104729 * i + 130003 * j + 17) % PRIME_MOD) % num_buckets


@dataclass
class PCYResult:
    num_buckets: int
    min_support_count: int
    l1_count: int
    freq_buckets_count: int
    freq_buckets_ratio: float
    theoretical_l1_pairs: int
    apriori_triples_counted: int
    c2_candidate_space: int
    c2_counted: int
    l2_count: int
    pruned_space_vs_theoretical_l1_pct: float
    pruned_counted_vs_theoretical_l1_pct: float
    pruned_vs_apriori_triples_pct: float
    bitmap_ram_kb: float
    pcy_pass2_ram_kb: float
    apriori_triangular_ram_kb: float
    apriori_triples_ram_kb: float
    meets_2_3_pruning_rule: bool
    runtime_ms: float
    frequent_pairs: Dict[Tuple[int, int], int]


def run_pcy(
    baskets: Sequence[Tuple[int, ...]],
    vocab_size_n: int,
    min_support_count: int,
    num_buckets: int = 5000,
    apriori_triples_counted_baseline: Optional[int] = None,
) -> PCYResult:
    """Cài đặt thuật toán PCY 2-pass chuẩn bằng Python thuần."""
    t0 = time.perf_counter()

    # ---------------- PASS 1: Đếm item đơn + Băm mọi cặp vào mảng bucket ----------------
    singleton_counts = array("I", [0]) * (vocab_size_n + 1)
    buckets = array("I", [0]) * num_buckets

    for basket in baskets:
        b_len = len(basket)
        for item in basket:
            singleton_counts[item] += 1
        for a in range(b_len - 1):
            i = basket[a]
            for b in range(a + 1, b_len):
                buckets[((104729 * i + 130003 * basket[b] + 17) % PRIME_MOD) % num_buckets] += 1

    # ---------------- GIỮA 2 PASS: Lọc L_1 & Nén bảng băm thành Bitmap 1-bit ----------------
    is_l1 = bytearray(vocab_size_n + 1)
    freq_items: List[int] = []
    for item_id in range(1, vocab_size_n + 1):
        if singleton_counts[item_id] >= min_support_count:
            is_l1[item_id] = 1
            freq_items.append(item_id)

    bitmap = CompactBitmap(num_buckets)
    for b_idx, cnt in enumerate(buckets):
        if cnt >= min_support_count:
            bitmap.set_bit(b_idx)
    del buckets

    m = len(freq_items)
    theoretical_l1_pairs = m * (m - 1) // 2

    # Không gian cặp ứng viên lý thuyết sau lọc Bitmap của PCY
    c2_candidate_space = 0
    for a in range(m - 1):
        i = freq_items[a]
        for b in range(a + 1, m):
            j = freq_items[b]
            if bitmap.get_bit(((104729 * i + 130003 * j + 17) % PRIME_MOD) % num_buckets):
                c2_candidate_space += 1

    # ---------------- PASS 2: Chỉ đếm các cặp thuộc L_1 x L_1 VÀ trúng frequent bucket ----------------
    c2_counts: Dict[Tuple[int, int], int] = {}
    apriori_seen_pairs: Optional[set[Tuple[int, int]]] = (
        set() if apriori_triples_counted_baseline is None else None
    )

    for basket in baskets:
        filtered = [x for x in basket if is_l1[x]]
        f_len = len(filtered)
        if f_len < 2:
            continue
        for a in range(f_len - 1):
            i = filtered[a]
            for b in range(a + 1, f_len):
                j = filtered[b]
                if apriori_seen_pairs is not None:
                    apriori_seen_pairs.add((i, j))
                if bitmap.get_bit(((104729 * i + 130003 * j + 17) % PRIME_MOD) % num_buckets):
                    pair = (i, j)
                    c2_counts[pair] = c2_counts.get(pair, 0) + 1

    c2_counted = len(c2_counts)
    l2 = {pair: cnt for pair, cnt in c2_counts.items() if cnt >= min_support_count}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ap_triples_cnt = (
        apriori_triples_counted_baseline
        if apriori_triples_counted_baseline is not None
        else len(apriori_seen_pairs or ())
    )

    pruned_space_vs_l1_pct = (
        (1.0 - c2_candidate_space / theoretical_l1_pairs) * 100.0 if theoretical_l1_pairs > 0 else 0.0
    )
    pruned_counted_vs_l1_pct = (
        (1.0 - c2_counted / theoretical_l1_pairs) * 100.0 if theoretical_l1_pairs > 0 else 0.0
    )
    pruned_vs_ap_triples_pct = (
        (1.0 - c2_counted / ap_triples_cnt) * 100.0 if ap_triples_cnt > 0 else 0.0
    )

    # Ước tính bộ nhớ Pass 2 (theo chuẩn lý thuyết MMDS: 4 bytes/int, 12 bytes/triple, 1 bit/bucket)
    bitmap_kb = bitmap.byte_size / 1024.0
    pcy_pass2_kb = (bitmap.byte_size + 12 * c2_counted) / 1024.0
    ap_triangular_kb = (4 * theoretical_l1_pairs) / 1024.0
    ap_triples_kb = (12 * ap_triples_cnt) / 1024.0

    # Đạt quy tắc cắt tỉa >= 2/3 so với C(|L_1|, 2) (tức số cặp phải lưu bằng Triples <= 1/3 * C(|L_1|, 2))
    meets_2_3 = pruned_counted_vs_l1_pct >= (200.0 / 3.0)

    return PCYResult(
        num_buckets=num_buckets,
        min_support_count=min_support_count,
        l1_count=m,
        freq_buckets_count=bitmap.ones_count,
        freq_buckets_ratio=bitmap.frequent_ratio,
        theoretical_l1_pairs=theoretical_l1_pairs,
        apriori_triples_counted=ap_triples_cnt,
        c2_candidate_space=c2_candidate_space,
        c2_counted=c2_counted,
        l2_count=len(l2),
        pruned_space_vs_theoretical_l1_pct=pruned_space_vs_l1_pct,
        pruned_counted_vs_theoretical_l1_pct=pruned_counted_vs_l1_pct,
        pruned_vs_apriori_triples_pct=pruned_vs_ap_triples_pct,
        bitmap_ram_kb=bitmap_kb,
        pcy_pass2_ram_kb=pcy_pass2_kb,
        apriori_triangular_ram_kb=ap_triangular_kb,
        apriori_triples_ram_kb=ap_triples_kb,
        meets_2_3_pruning_rule=meets_2_3,
        runtime_ms=elapsed_ms,
        frequent_pairs=l2,
    )


def benchmark_pcy_buckets(
    baskets: Sequence[Tuple[int, ...]],
    vocab_size_n: int,
    min_support_count: int,
    bucket_sizes: Sequence[int],
    apriori_l2_ground_truth: Dict[Tuple[int, int], int],
    apriori_triples_counted_baseline: int,
) -> List[PCYResult]:
    """Chạy benchmark PCY qua nhiều mức `num_buckets` và kiểm định khớp 100% tập L_2 với A-Priori."""
    results: List[PCYResult] = []
    for num_b in bucket_sizes:
        res = run_pcy(
            baskets=baskets,
            vocab_size_n=vocab_size_n,
            min_support_count=min_support_count,
            num_buckets=num_b,
            apriori_triples_counted_baseline=apriori_triples_counted_baseline,
        )
        if res.frequent_pairs != apriori_l2_ground_truth:
            raise AssertionError(
                f"Sai lệch kết quả L_2 tại num_buckets={num_b}: "
                f"|L2_PCY|={res.l2_count} != |L2_Apriori|={len(apriori_l2_ground_truth)}"
            )
        results.append(res)
    return results
