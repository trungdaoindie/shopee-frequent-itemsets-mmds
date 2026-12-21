"""
Lưu trữ Đếm cặp (Triangular vs Triples), A-Priori (k=1..3), Maximal & Luật kết hợp
==================================================================================
Đáp ứng đầy đủ đặc tả kỹ thuật Mục 3:
- So sánh lưu trữ cặp: Tính số cặp lý thuyết C(n, 2), số cặp thực tế xuất hiện,
  mật độ cặp (density), dung lượng RAM (MB, giả định 4 bytes/int) của Triangular-Matrix
  (4 * C(n,2) bytes) vs Triples Method ([i, j, c] = 12 bytes/cặp xuất hiện),
  và kiểm chứng ngưỡng mật độ hòa vốn 1/3 (MMDS Mục 6.2.2).
- A-Priori tổng quát (k=1..3+): Thực hiện đầy đủ vòng lặp C_k -> L_k, áp dụng tính đơn điệu
  (Monotonicity) để cắt tỉa. Trả về thống kê |L_1|, |C_2| lý thuyết, |C_2| thực đếm,
  |L_2|, |C_3|, |L_3| và thời gian chạy.
- Maximal Frequent Itemsets: Tìm tập mục phổ biến cực đại (không có tập cha phổ biến).
- Association Rules (I -> j): Tính support, confidence, và interest = Conf(I -> j) - P(j).
  Hỗ trợ trích xuất cả top luật có Interest dương cao và Interest âm rõ rệt.
"""

from __future__ import annotations

import itertools
import time
import tracemalloc
from array import array
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


BYTES_PER_INT = 4
MB_DIVISOR = 1024.0 * 1024.0


@dataclass
class PairStorageComparison:
    stage_label: str
    num_items: int
    theoretical_pairs_cn2: int
    observed_nonzero_pairs: int
    pair_density: float
    density_threshold_1_3: float
    is_density_above_1_3: bool
    triangular_ram_mb: float
    triples_ram_mb: float
    optimal_storage_method: str
    triangular_actual_peak_mb: float
    triples_actual_peak_mb: float
    triangular_runtime_ms: float
    triples_runtime_ms: float
    frequent_pairs_count: int


def triangular_index(i: int, j: int, n: int) -> int:
    """Công thức chỉ mục mảng tam giác 1 chiều cho 1 <= i < j <= n (MMDS Mục 6.2.2)."""
    return (i - 1) * n - ((i - 1) * i) // 2 + (j - i - 1)


def count_pairs_triangular(
    baskets: Sequence[Tuple[int, ...]],
    vocab_size_n: int,
    min_support_count: int,
) -> Tuple[Dict[Tuple[int, int], int], int, float, float]:
    """Đếm cặp bằng Ma trận Tam giác phẳng (mảng C unsigned int 4-byte kích thước C(n,2))."""
    total_pairs = vocab_size_n * (vocab_size_n - 1) // 2
    tracemalloc.start()
    t0 = time.perf_counter()

    tri_counts = array("I", [0]) * total_pairs
    n = vocab_size_n
    for basket in baskets:
        b_len = len(basket)
        for a in range(b_len - 1):
            i = basket[a]
            row_offset = (i - 1) * n - ((i - 1) * i) // 2 - i - 1
            for b in range(a + 1, b_len):
                tri_counts[row_offset + basket[b]] += 1

    frequent_pairs: Dict[Tuple[int, int], int] = {}
    nonzero_pairs = 0
    pos = 0
    for i in range(1, n):
        for j in range(i + 1, n + 1):
            c = tri_counts[pos]
            if c > 0:
                nonzero_pairs += 1
                if c >= min_support_count:
                    frequent_pairs[(i, j)] = c
            pos += 1

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    buf_bytes = tri_counts.buffer_info()[1] * tri_counts.itemsize
    del tri_counts
    actual_mb = max(peak_bytes, buf_bytes) / MB_DIVISOR
    return frequent_pairs, nonzero_pairs, actual_mb, runtime_ms


def count_pairs_triples(
    baskets: Sequence[Tuple[int, ...]],
    vocab_size_n: int,
    min_support_count: int,
) -> Tuple[Dict[Tuple[int, int], int], int, float, float]:
    """Đếm cặp theo phương pháp Triples ([i, j, count] = 3 * 4 bytes = 12 bytes/cặp thực sự xuất hiện)."""
    _ = vocab_size_n
    tracemalloc.start()
    t0 = time.perf_counter()

    pair_counts: Dict[Tuple[int, int], int] = {}
    for basket in baskets:
        b_len = len(basket)
        for a in range(b_len - 1):
            i = basket[a]
            for b in range(a + 1, b_len):
                pair = (i, basket[b])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

    nonzero_pairs = len(pair_counts)
    frequent_pairs = {p: c for p, c in pair_counts.items() if c >= min_support_count}

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    actual_mb = peak_bytes / MB_DIVISOR
    return frequent_pairs, nonzero_pairs, actual_mb, runtime_ms


def compare_pair_storage_methods(
    baskets: Sequence[Tuple[int, ...]],
    vocab_size_n: int,
    min_support_count: int,
) -> List[PairStorageComparison]:
    """
    So sánh toàn diện Triangular-Matrix vs Triples Method và kiểm chứng ngưỡng mật độ 1/3
    trên cả 2 giai đoạn:
    1) Pass 1 Ngây thơ (toàn bộ từ vựng 1..n): mật độ rất thấp (< 1/3) => Triples tiết kiệm RAM hơn.
    2) Pass 2 A-Priori (chỉ các từ phổ biến L_1 tái đánh số 1..m): mật độ rất cao (> 1/3) => Triangular nén thắng!
    """
    results: List[PairStorageComparison] = []

    # 1. So sánh trên toàn bộ không gian từ vựng n (Naive Pass 1)
    cn2 = vocab_size_n * (vocab_size_n - 1) // 2
    freq_tri, nz_tri, peak_tri_mb, time_tri_ms = count_pairs_triangular(
        baskets, vocab_size_n, min_support_count
    )
    freq_trp, nz_trp, peak_trp_mb, time_trp_ms = count_pairs_triples(
        baskets, vocab_size_n, min_support_count
    )
    if freq_tri != freq_trp or nz_tri != nz_trp:
        raise AssertionError("Kết quả đếm cặp không khớp giữa Triangular Matrix và Triples!")

    density_full = nz_tri / cn2 if cn2 > 0 else 0.0
    tri_ram_mb = (BYTES_PER_INT * cn2) / MB_DIVISOR
    trp_ram_mb = (3 * BYTES_PER_INT * nz_tri) / MB_DIVISOR
    above_1_3_full = density_full > (1.0 / 3.0)

    results.append(
        PairStorageComparison(
            stage_label=" Toàn tập từ vựng (1..n - Naive Pass 1)",
            num_items=vocab_size_n,
            theoretical_pairs_cn2=cn2,
            observed_nonzero_pairs=nz_tri,
            pair_density=density_full,
            density_threshold_1_3=1.0 / 3.0,
            is_density_above_1_3=above_1_3_full,
            triangular_ram_mb=tri_ram_mb,
            triples_ram_mb=trp_ram_mb,
            optimal_storage_method="Triangular-Matrix" if above_1_3_full else "Triples Method ([i, j, c])",
            triangular_actual_peak_mb=peak_tri_mb,
            triples_actual_peak_mb=peak_trp_mb,
            triangular_runtime_ms=time_tri_ms,
            triples_runtime_ms=time_trp_ms,
            frequent_pairs_count=len(freq_tri),
        )
    )

    # 2. So sánh trên tập mục đơn phổ biến L_1 sau cắt tỉa A-Priori (tái đánh số 1..m)
    singleton_counts = array("I", [0]) * (vocab_size_n + 1)
    for b in baskets:
        for x in b:
            singleton_counts[x] += 1
    l1_items = [i for i in range(1, vocab_size_n + 1) if singleton_counts[i] >= min_support_count]
    m = len(l1_items)
    old_to_compact = array("I", [0]) * (vocab_size_n + 1)
    for cid, oid in enumerate(l1_items, start=1):
        old_to_compact[oid] = cid

    filtered_baskets = []
    for b in baskets:
        fb = tuple(old_to_compact[x] for x in b if old_to_compact[x] != 0)
        if len(fb) >= 2:
            filtered_baskets.append(fb)

    cm2 = m * (m - 1) // 2
    freq_c_tri, nz_c_tri, peak_c_tri_mb, time_c_tri_ms = count_pairs_triangular(
        filtered_baskets, m, min_support_count
    )
    _, nz_c_trp, peak_c_trp_mb, time_c_trp_ms = count_pairs_triples(
        filtered_baskets, m, min_support_count
    )
    density_l1 = nz_c_tri / cm2 if cm2 > 0 else 0.0
    c_tri_ram_mb = (BYTES_PER_INT * cm2) / MB_DIVISOR
    c_trp_ram_mb = (3 * BYTES_PER_INT * nz_c_trp) / MB_DIVISOR
    above_1_3_l1 = density_l1 > (1.0 / 3.0)

    results.append(
        PairStorageComparison(
            stage_label="Sau lọc L1 A-Priori (1..m - Pass 2)",
            num_items=m,
            theoretical_pairs_cn2=cm2,
            observed_nonzero_pairs=nz_c_tri,
            pair_density=density_l1,
            density_threshold_1_3=1.0 / 3.0,
            is_density_above_1_3=above_1_3_l1,
            triangular_ram_mb=c_tri_ram_mb,
            triples_ram_mb=c_trp_ram_mb,
            optimal_storage_method="Triangular-Matrix" if above_1_3_l1 else "Triples Method ([i, j, c])",
            triangular_actual_peak_mb=peak_c_tri_mb,
            triples_actual_peak_mb=peak_c_trp_mb,
            triangular_runtime_ms=time_c_tri_ms,
            triples_runtime_ms=time_c_trp_ms,
            frequent_pairs_count=len(freq_c_tri),
        )
    )

    return results


def _generate_ck_from_lk_minus_1(
    prev_frequent_sorted: List[Tuple[int, ...]],
    k: int,
) -> List[Tuple[int, ...]]:
    """
    Sinh tập ứng viên C_k từ L_{k-1} bằng tự kết tiền tố (k-2 phần tử đầu) và
    cắt tỉa đơn điệu A-Priori (mọi tập con k-1 phần tử phải nằm trong L_{k-1}).
    """
    if not prev_frequent_sorted:
        return []
    prev_set: Set[Tuple[int, ...]] = set(prev_frequent_sorted)
    candidates: List[Tuple[int, ...]] = []
    m = len(prev_frequent_sorted)

    for idx_a in range(m):
        a = prev_frequent_sorted[idx_a]
        prefix = a[: k - 2]
        for idx_b in range(idx_a + 1, m):
            b = prev_frequent_sorted[idx_b]
            if b[: k - 2] != prefix:
                break
            cand = a + (b[k - 2],)
            valid = True
            for drop_idx in range(k - 2):
                if (cand[:drop_idx] + cand[drop_idx + 1 :]) not in prev_set:
                    valid = False
                    break
            if valid:
                candidates.append(cand)
    return candidates


@dataclass
class AprioriResult:
    min_support_count: int
    num_baskets: int
    vocab_size_n: int
    l1_count: int
    c2_theoretical_count: int
    c2_actual_counted: int
    l2_count: int
    c3_theoretical_count: int
    c3_actual_counted: int
    l3_count: int
    candidate_counts_by_k: Dict[int, int]
    actual_counted_by_k: Dict[int, int]
    frequent_by_k: Dict[int, Dict[Tuple[int, ...], int]]
    pass_runtimes_ms: Dict[int, float]
    total_runtime_ms: float


def run_apriori(
    baskets: Sequence[Tuple[int, ...]],
    vocab_size_n: int,
    min_support_count: int,
    max_k: Optional[int] = 3,
    use_compact_matrix_pass2: bool = True,
) -> AprioriResult:
    """
    Cài đặt vòng lặp A-Priori tổng quát C_k -> L_k (mặc định k = 1..3; hỗ trợ max_k bất kỳ).
    Đo chính xác cả |C_2| lý thuyết = C(|L_1|, 2) lẫn |C_2| thực đếm (số cặp ứng viên thực sự xuất hiện).
    """
    t_start = time.perf_counter()
    candidate_counts_by_k: Dict[int, int] = {}
    actual_counted_by_k: Dict[int, int] = {}
    frequent_by_k: Dict[int, Dict[Tuple[int, ...], int]] = {}
    pass_runtimes_ms: Dict[int, float] = {}

    # ---------------- PASS 1: C_1 -> L_1 ----------------
    t1 = time.perf_counter()
    singleton_counts = array("I", [0]) * (vocab_size_n + 1)
    for basket in baskets:
        for item in basket:
            singleton_counts[item] += 1

    l1: Dict[Tuple[int, ...], int] = {}
    freq_items_sorted: List[int] = []
    nonzero_c1 = 0
    for item_id in range(1, vocab_size_n + 1):
        c = singleton_counts[item_id]
        if c > 0:
            nonzero_c1 += 1
            if c >= min_support_count:
                l1[(item_id,)] = c
                freq_items_sorted.append(item_id)

    candidate_counts_by_k[1] = vocab_size_n
    actual_counted_by_k[1] = nonzero_c1
    frequent_by_k[1] = l1
    pass_runtimes_ms[1] = (time.perf_counter() - t1) * 1000.0

    m = len(freq_items_sorted)
    c2_theoretical = m * (m - 1) // 2
    c2_actual = 0

    if (max_k is not None and max_k < 2) or m < 2:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return AprioriResult(
            min_support_count=min_support_count,
            num_baskets=len(baskets),
            vocab_size_n=vocab_size_n,
            l1_count=m,
            c2_theoretical_count=c2_theoretical,
            c2_actual_counted=0,
            l2_count=0,
            c3_theoretical_count=0,
            c3_actual_counted=0,
            l3_count=0,
            candidate_counts_by_k=candidate_counts_by_k,
            actual_counted_by_k=actual_counted_by_k,
            frequent_by_k=frequent_by_k,
            pass_runtimes_ms=pass_runtimes_ms,
            total_runtime_ms=total_ms,
        )

    # ---------------- PASS 2: C_2 -> L_2 ----------------
    t2 = time.perf_counter()
    old_to_compact = array("I", [0]) * (vocab_size_n + 1)
    for cid, oid in enumerate(freq_items_sorted, start=1):
        old_to_compact[oid] = cid

    l2: Dict[Tuple[int, ...], int] = {}
    if use_compact_matrix_pass2:
        compact_tri = array("I", [0]) * c2_theoretical
        for basket in baskets:
            filtered = [old_to_compact[x] for x in basket if old_to_compact[x] != 0]
            f_len = len(filtered)
            if f_len < 2:
                continue
            for a in range(f_len - 1):
                ci = filtered[a]
                row_offset = (ci - 1) * m - ((ci - 1) * ci) // 2 - ci - 1
                for b in range(a + 1, f_len):
                    compact_tri[row_offset + filtered[b]] += 1

        pos = 0
        for ci in range(1, m):
            orig_i = freq_items_sorted[ci - 1]
            for cj in range(ci + 1, m + 1):
                c = compact_tri[pos]
                if c > 0:
                    c2_actual += 1
                    if c >= min_support_count:
                        l2[(orig_i, freq_items_sorted[cj - 1])] = c
                pos += 1
        del compact_tri
    else:
        c2_counts: Dict[Tuple[int, int], int] = {}
        for basket in baskets:
            filtered_orig = [x for x in basket if old_to_compact[x] != 0]
            f_len = len(filtered_orig)
            if f_len < 2:
                continue
            for a in range(f_len - 1):
                oi = filtered_orig[a]
                for b in range(a + 1, f_len):
                    pair = (oi, filtered_orig[b])
                    c2_counts[pair] = c2_counts.get(pair, 0) + 1
        c2_actual = len(c2_counts)
        l2 = {p: c for p, c in c2_counts.items() if c >= min_support_count}

    candidate_counts_by_k[2] = c2_theoretical
    actual_counted_by_k[2] = c2_actual
    frequent_by_k[2] = l2
    pass_runtimes_ms[2] = (time.perf_counter() - t2) * 1000.0

    # ---------------- PASS k >= 3: C_k -> L_k ----------------
    k = 3
    while (max_k is None or k <= max_k) and len(frequent_by_k.get(k - 1, {})) >= k:
        tk = time.perf_counter()
        prev_sorted = sorted(frequent_by_k[k - 1].keys())
        ck_list = _generate_ck_from_lk_minus_1(prev_sorted, k)
        candidate_counts_by_k[k] = len(ck_list)
        if not ck_list:
            actual_counted_by_k[k] = 0
            frequent_by_k[k] = {}
            pass_runtimes_ms[k] = (time.perf_counter() - tk) * 1000.0
            break

        ck_counts: Dict[Tuple[int, ...], int] = {cand: 0 for cand in ck_list}
        active_items = {item for cand in ck_list for item in cand}
        is_active = bytearray(vocab_size_n + 1)
        for item in active_items:
            is_active[item] = 1

        for basket in baskets:
            filtered = [x for x in basket if is_active[x]]
            if len(filtered) < k:
                continue
            for comb in itertools.combinations(filtered, k):
                if comb in ck_counts:
                    ck_counts[comb] += 1

        nonzero_ck = sum(1 for c in ck_counts.values() if c > 0)
        lk = {cand: c for cand, c in ck_counts.items() if c >= min_support_count}
        actual_counted_by_k[k] = nonzero_ck
        frequent_by_k[k] = lk
        pass_runtimes_ms[k] = (time.perf_counter() - tk) * 1000.0
        if not lk:
            break
        k += 1

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return AprioriResult(
        min_support_count=min_support_count,
        num_baskets=len(baskets),
        vocab_size_n=vocab_size_n,
        l1_count=m,
        c2_theoretical_count=c2_theoretical,
        c2_actual_counted=c2_actual,
        l2_count=len(frequent_by_k.get(2, {})),
        c3_theoretical_count=candidate_counts_by_k.get(3, 0),
        c3_actual_counted=actual_counted_by_k.get(3, 0),
        l3_count=len(frequent_by_k.get(3, {})),
        candidate_counts_by_k=candidate_counts_by_k,
        actual_counted_by_k=actual_counted_by_k,
        frequent_by_k=frequent_by_k,
        pass_runtimes_ms=pass_runtimes_ms,
        total_runtime_ms=total_ms,
    )


def extract_maximal_and_closed(
    frequent_by_k: Dict[int, Dict[Tuple[int, ...], int]],
) -> Tuple[Dict[Tuple[int, ...], int], Dict[Tuple[int, ...], int]]:
    """
    Tìm các tập mục phổ biến Cực đại (Maximal: không có tập cha nào phổ biến trong L)
    và tập Đóng (Closed: không có tập cha phổ biến nào cùng support).
    Trả về dict {itemset_tuple: support_count}.
    """
    maximal: Dict[Tuple[int, ...], int] = {}
    closed: Dict[Tuple[int, ...], int] = {}

    levels = sorted(k for k, d in frequent_by_k.items() if d)
    if not levels:
        return maximal, closed

    max_level = max(levels)
    for k in levels:
        curr_dict = frequent_by_k[k]
        next_dict = frequent_by_k.get(k + 1, {})
        next_sets = [(frozenset(y), sup_y) for y, sup_y in next_dict.items()]

        for x_tuple, sup_x in curr_dict.items():
            if k == max_level or not next_sets:
                maximal[x_tuple] = sup_x
                closed[x_tuple] = sup_x
                continue

            x_set = frozenset(x_tuple)
            has_freq_superset = False
            has_equal_sup_superset = False
            for y_set, sup_y in next_sets:
                if x_set.issubset(y_set):
                    has_freq_superset = True
                    if sup_y == sup_x:
                        has_equal_sup_superset = True
                        break
            if not has_freq_superset:
                maximal[x_tuple] = sup_x
            if not has_equal_sup_superset:
                closed[x_tuple] = sup_x

    return maximal, closed


@dataclass
class AssociationRuleRecord:
    antecedent_ids: Tuple[int, ...]
    consequent_id: int
    support_count: int
    support_rel: float
    antecedent_support_rel: float
    consequent_prior_prob: float
    confidence: float
    interest: float
    lift: float
    meets_min_confidence: bool


def generate_association_rules(
    frequent_by_k: Dict[int, Dict[Tuple[int, ...], int]],
    num_baskets: int,
    min_confidence: float = 0.30,
    include_negative_interest_below_min_conf: bool = True,
    negative_interest_cutoff: float = -0.10,
) -> List[AssociationRuleRecord]:
    """
    Sinh luật kết hợp I -> j từ các tập phổ biến bậc k >= 2 (MMDS Mục 6.1.3):
    - Confidence(I -> j) = Support(I U {j}) / Support(I)
    - Interest(I -> j)   = Confidence(I -> j) - P(j)
    Trả về đầy đủ các luật đạt `min_confidence` VÀ cả các luật có Interest âm rõ rệt
    (`interest <= negative_interest_cutoff`, ví dụ {tệ} -> SENT_POS hoặc {đẹp} -> SENT_NONPOS)
    để phục vụ phân tích hai chiều Interest dương / Interest âm theo đúng yêu cầu Mục 3.
    """
    if num_baskets <= 0:
        return []

    l1 = frequent_by_k.get(1, {})
    rules: List[AssociationRuleRecord] = []

    for k, level_dict in sorted(frequent_by_k.items()):
        if k < 2 or not level_dict:
            continue
        prev_dict = frequent_by_k.get(k - 1, {})
        for itemset, sup_union in level_dict.items():
            sup_rel = sup_union / num_baskets
            for pos in range(k):
                consequent = itemset[pos]
                antecedent = itemset[:pos] + itemset[pos + 1 :]
                sup_ant = prev_dict.get(antecedent, 0)
                sup_cons = l1.get((consequent,), 0)
                if sup_ant == 0 or sup_cons == 0:
                    continue

                conf = sup_union / sup_ant
                p_j = sup_cons / num_baskets
                interest = conf - p_j
                meets_conf = conf >= min_confidence

                if not meets_conf:
                    if not (include_negative_interest_below_min_conf and interest <= negative_interest_cutoff):
                        continue

                lift = conf / p_j if p_j > 0 else 0.0
                rules.append(
                    AssociationRuleRecord(
                        antecedent_ids=antecedent,
                        consequent_id=consequent,
                        support_count=sup_union,
                        support_rel=sup_rel,
                        antecedent_support_rel=sup_ant / num_baskets,
                        consequent_prior_prob=p_j,
                        confidence=conf,
                        interest=interest,
                        lift=lift,
                        meets_min_confidence=meets_conf,
                    )
                )

    rules.sort(key=lambda r: (r.interest, r.confidence, r.support_count), reverse=True)
    return rules
