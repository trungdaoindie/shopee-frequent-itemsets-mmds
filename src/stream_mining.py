"""
Khai phá Luồng dữ liệu (Stream Mining): Thuật toán Decaying Windows & Concept Drift
===================================================================================
Ánh xạ lý thuyết MMDS Chương 6 (Mục 6.5.2):
- Tại mỗi bước thời gian t khi basket mới đến:
    1) Nhân toàn bộ score hiện có với (1 - c).
    2) Cộng +1 cho các item đơn xuất hiện trong basket; đối với các cặp {i, j},
       áp dụng mẹo A-Priori: CHỈ khởi tạo / cộng score cặp khi CẢ 2 item đơn i và j
       đều đã đang được theo dõi trong bộ nhớ (tức có score >= 0.5 từ trước).
    3) Loại bỏ ngay mọi item đơn / cặp có score < 0.5.
- Mô phỏng luồng Concept Drift: nửa đầu thiên về review tích cực (`SENT_POS`),
  nửa sau bùng phát review không tích cực (`SENT_NONPOS` – giả lập sự cố đợt Sale lớn),
  ghi lại lịch sử score của các cặp item tiêu biểu theo thời gian.
"""

from __future__ import annotations

import heapq
import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Sequence, Tuple


def build_shopee_concept_drift_stream(
    baskets: Sequence[Tuple[int, ...]],
    labels: Sequence[int],
    target_length: int = 8000,
    seed: int = 42,
) -> Tuple[List[Tuple[int, ...]], List[int], int]:
    """
    Tạo luồng giả lập Concept Drift gồm 2 giai đoạn rõ rệt từ các giỏ đánh giá Shopee thật:
    - Nửa đầu (0 .. T/2 - 1): Giai đoạn vận hành tốt (88% review tích cực, 12% không tích cực).
    - Nửa sau (T/2 .. T - 1): Sự cố đợt Sale lớn (12% review tích cực, 88% không tích cực).
    """
    rng = random.Random(seed)
    pos_pool = [b for b, lbl in zip(baskets, labels) if lbl == 1]
    neg_pool = [b for b, lbl in zip(baskets, labels) if lbl == 0]

    if not pos_pool or not neg_pool:
        stream_b = list(baskets)
        stream_l = list(labels)
        return stream_b, stream_l, len(stream_b) // 2

    drift_step = target_length // 2
    stream_baskets: List[Tuple[int, ...]] = []
    stream_labels: List[int] = []

    for step in range(target_length):
        prob_pos = 0.88 if step < drift_step else 0.12
        if rng.random() < prob_pos:
            stream_baskets.append(rng.choice(pos_pool))
            stream_labels.append(1)
        else:
            stream_baskets.append(rng.choice(neg_pool))
            stream_labels.append(0)

    return stream_baskets, stream_labels, drift_step


class ExactDecayingScoreTable:
    """
    Bảng điểm Decaying Windows chính xác tuyệt đối với ngưỡng cắt tỉa `score < 0.5`.
    Sử dụng dấu thời gian + hàng đợi ưu tiên (Min-Heap) đặt lịch cắt tỉa đúng bước t
    mà điểm rơi xuống dưới 0.5, đảm bảo kết quả trùng khớp 100% với phép nhân tuần tự toàn bảng.
    """

    def __init__(self, decay_c: float, prune_threshold: float = 0.5) -> None:
        if not (0.0 < decay_c < 1.0):
            raise ValueError("Hằng số suy giảm c phải nằm trong khoảng (0, 1).")
        self.c: float = decay_c
        self.one_minus_c: float = 1.0 - decay_c
        self.log_one_minus_c: float = math.log1p(-decay_c)
        self.prune_threshold: float = prune_threshold
        self._scores: Dict[Hashable, float] = {}
        self._last_step: Dict[Hashable, int] = {}
        self._version: Dict[Hashable, int] = {}
        self._heap: List[Tuple[int, int, Hashable]] = []

    def _schedule_expiry(self, key: Hashable, score: float, step: int) -> None:
        ver = self._version.get(key, 0) + 1
        self._version[key] = ver
        if score < self.prune_threshold:
            exp_step = step
        else:
            ratio = math.log(self.prune_threshold / score) / self.log_one_minus_c
            exp_step = step + max(1, int(math.floor(ratio)))
        heapq.heappush(self._heap, (exp_step, ver, key))

    def contains(self, key: Hashable) -> bool:
        return key in self._scores

    @property
    def active_count(self) -> int:
        return len(self._scores)

    def current_score(self, key: Hashable, step: int) -> float:
        if key not in self._scores:
            return 0.0
        dt = step - self._last_step[key]
        return self._scores[key] * (self.one_minus_c ** dt) if dt > 0 else self._scores[key]

    def advance_step(
        self,
        existing_hits: Sequence[Hashable],
        new_initializations: Sequence[Hashable],
        step: int,
    ) -> None:
        for key in existing_hits:
            dt = step - self._last_step[key]
            new_val = self._scores[key] * (self.one_minus_c ** dt) + 1.0
            self._scores[key] = new_val
            self._last_step[key] = step
            self._schedule_expiry(key, new_val, step)

        if 1.0 >= self.prune_threshold:
            for key in new_initializations:
                self._scores[key] = 1.0
                self._last_step[key] = step
                self._schedule_expiry(key, 1.0, step)

        while self._heap and self._heap[0][0] <= step:
            _, ver, key = heapq.heappop(self._heap)
            if self._version.get(key) != ver or key not in self._scores:
                continue
            if self.current_score(key, step) < self.prune_threshold:
                del self._scores[key]
                del self._last_step[key]
                del self._version[key]
            else:
                heapq.heappush(self._heap, (step + 1, ver, key))

    def snapshot(self, step: int) -> Dict[Hashable, float]:
        return {k: self.current_score(k, step) for k in self._scores}


@dataclass
class DecayHistoryRecord:
    step: int
    drift_step: int
    active_singletons: int
    active_pairs_apriori_trick: int
    active_pairs_naive: int
    pair_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class DecayingStreamResult:
    decay_c: float
    total_steps: int
    drift_step: int
    peak_singletons: int
    peak_pairs_apriori_trick: int
    peak_pairs_naive: int
    pair_memory_saving_pct: float
    runtime_ms: float
    final_top_pairs: List[Tuple[Tuple[int, int], float]]
    history: List[DecayHistoryRecord]


def run_decaying_windows_stream(
    stream_baskets: Sequence[Tuple[int, ...]],
    decay_c: float = 0.002,
    drift_step: Optional[int] = None,
    tracked_pair_labels: Optional[Dict[str, Tuple[int, int]]] = None,
    record_every: int = 40,
) -> DecayingStreamResult:
    """
    Chạy Decaying Windows trên luồng basket với mẹo A-Priori (chỉ khởi tạo/cộng score cặp
    khi cả 2 item đơn đều đang được theo dõi trong bảng đơn mục với score >= 0.5).
    """
    t0 = time.perf_counter()
    n_steps = len(stream_baskets)
    if drift_step is None:
        drift_step = n_steps // 2

    singleton_tbl = ExactDecayingScoreTable(decay_c=decay_c, prune_threshold=0.5)
    pair_apriori_tbl = ExactDecayingScoreTable(decay_c=decay_c, prune_threshold=0.5)
    pair_naive_tbl = ExactDecayingScoreTable(decay_c=decay_c, prune_threshold=0.5)

    peak_s = 0
    peak_p_ap = 0
    peak_p_naive = 0
    history: List[DecayHistoryRecord] = []

    for step, basket in enumerate(stream_baskets, start=1):
        b_len = len(basket)
        pre_tracked = [singleton_tbl.contains(x) for x in basket]

        ap_hits: List[Tuple[int, int]] = []
        ap_new: List[Tuple[int, int]] = []
        nv_hits: List[Tuple[int, int]] = []
        nv_new: List[Tuple[int, int]] = []

        for a in range(b_len - 1):
            i = basket[a]
            i_alive = pre_tracked[a]
            for b in range(a + 1, b_len):
                pair = (i, basket[b])
                if pair_apriori_tbl.contains(pair):
                    ap_hits.append(pair)
                elif i_alive and pre_tracked[b]:
                    ap_new.append(pair)

                if pair_naive_tbl.contains(pair):
                    nv_hits.append(pair)
                else:
                    nv_new.append(pair)

        pair_apriori_tbl.advance_step(ap_hits, ap_new, step=step)
        pair_naive_tbl.advance_step(nv_hits, nv_new, step=step)

        s_hits = [x for x, alive in zip(basket, pre_tracked) if alive]
        s_new = [x for x, alive in zip(basket, pre_tracked) if not alive]
        singleton_tbl.advance_step(s_hits, s_new, step=step)

        cur_s = singleton_tbl.active_count
        cur_p_ap = pair_apriori_tbl.active_count
        cur_p_nv = pair_naive_tbl.active_count
        peak_s = max(peak_s, cur_s)
        peak_p_ap = max(peak_p_ap, cur_p_ap)
        peak_p_naive = max(peak_p_naive, cur_p_nv)

        if step == 1 or step % record_every == 0 or step == n_steps:
            p_scores: Dict[str, float] = {}
            if tracked_pair_labels:
                for label_str, p_tuple in tracked_pair_labels.items():
                    p_scores[label_str] = round(pair_apriori_tbl.current_score(p_tuple, step), 4)
            history.append(
                DecayHistoryRecord(
                    step=step,
                    drift_step=drift_step,
                    active_singletons=cur_s,
                    active_pairs_apriori_trick=cur_p_ap,
                    active_pairs_naive=cur_p_nv,
                    pair_scores=p_scores,
                )
            )

    final_snap = pair_apriori_tbl.snapshot(n_steps)
    top_pairs = sorted(final_snap.items(), key=lambda kv: kv[1], reverse=True)[:25]
    saving_pct = (1.0 - peak_p_ap / peak_p_naive) * 100.0 if peak_p_naive > 0 else 0.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return DecayingStreamResult(
        decay_c=decay_c,
        total_steps=n_steps,
        drift_step=drift_step,
        peak_singletons=peak_s,
        peak_pairs_apriori_trick=peak_p_ap,
        peak_pairs_naive=peak_p_naive,
        pair_memory_saving_pct=saving_pct,
        runtime_ms=elapsed_ms,
        final_top_pairs=top_pairs,
        history=history,
    )
