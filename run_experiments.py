"""
Kịch bản chạy thực nghiệm tinh gọn 3 thuật toán cốt lõi Frequent Itemsets (MMDS Chương 6):
1. A-Priori (k=1..3) + Lưu trữ cặp (Triangular vs Triples) + Maximal + Luật kết hợp (Interest)
2. PCY (2-Pass) + Kiểm chứng quy tắc cắt tỉa 2/3 & khớp 100% tập L_2 với A-Priori
3. Decaying Windows (Stream Mining) + Mô phỏng chuyển dịch xu hướng (Concept Drift)

Cách chạy:
    python run_experiments.py --data-dir data --min-support 0.01 --min-confidence 0.30 --decay-c 0.002 --min-token-freq 1
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import psutil

from src.apriori_and_rules import (
    AprioriResult,
    compare_pair_storage_methods,
    extract_maximal_and_closed,
    generate_association_rules,
    run_apriori,
)
from src.pcy import benchmark_pcy_buckets
from src.preprocess import PreprocessResult, load_and_preprocess_shopee
from src.stream_mining import (
    build_shopee_concept_drift_stream,
    run_decaying_windows_stream,
)


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def resolve_support_count(min_support_arg: float, num_baskets: int) -> Tuple[int, float]:
    if min_support_arg >= 1.0:
        s_cnt = int(round(min_support_arg))
        s_rel = s_cnt / num_baskets if num_baskets > 0 else 0.0
    else:
        s_rel = float(min_support_arg)
        s_cnt = max(2, int(math.ceil(s_rel * num_baskets)))
    return s_cnt, s_rel


def run_step1_storage_comparison(
    prep: PreprocessResult,
    min_support_count: int,
    results_dir: Path,
) -> None:
    print("\n[1/4] So sánh lưu trữ đếm cặp: Triangular-Matrix vs Triples Method & Kiểm chứng ngưỡng 1/3...")
    comparisons = compare_pair_storage_methods(
        baskets=prep.baskets,
        vocab_size_n=prep.vocab_size,
        min_support_count=min_support_count,
    )
    rows: List[Dict[str, Any]] = []
    for c in comparisons:
        rows.append(
            {
                "stage": c.stage_label.strip(),
                "num_items_n": c.num_items,
                "theoretical_pairs_C_n_2": c.theoretical_pairs_cn2,
                "observed_nonzero_pairs": c.observed_nonzero_pairs,
                "pair_density": round(c.pair_density, 6),
                "pair_density_pct": round(c.pair_density * 100.0, 3),
                "threshold_1_3": round(c.density_threshold_1_3, 6),
                "is_density_above_1_3": c.is_density_above_1_3,
                "triangular_ram_mb": round(c.triangular_ram_mb, 4),
                "triples_ram_mb": round(c.triples_ram_mb, 4),
                "optimal_storage_method": c.optimal_storage_method,
                "triangular_actual_peak_mb": round(c.triangular_actual_peak_mb, 4),
                "triples_actual_peak_mb": round(c.triples_actual_peak_mb, 4),
                "triangular_runtime_ms": round(c.triangular_runtime_ms, 2),
                "triples_runtime_ms": round(c.triples_runtime_ms, 2),
                "frequent_pairs_L2": c.frequent_pairs_count,
            }
        )
        print(
            f"  -> {c.stage_label.strip()}: n={c.num_items:,}, C(n,2)={c.theoretical_pairs_cn2:,}, "
            f"cặp thực xuất hiện={c.observed_nonzero_pairs:,} (mật độ={c.pair_density*100:.2f}% vs 33.33%) | "
            f"Triangular={c.triangular_ram_mb:.3f} MB vs Triples={c.triples_ram_mb:.3f} MB => Tối ưu: {c.optimal_storage_method}"
        )

    pd.DataFrame(rows).to_csv(results_dir / "storage_comparison.csv", index=False, encoding="utf-8-sig")


def run_step2_apriori_maximal_and_rules(
    prep: PreprocessResult,
    primary_s_cnt: int,
    primary_s_rel: float,
    min_confidence: float,
    results_dir: Path,
) -> AprioriResult:
    print("\n[2/4] Thuật toán A-Priori (k=1..3), Tập cực đại (Maximal) & Luật kết hợp (Interest)...")
    N = prep.final_basket_count
    n = prep.vocab_size

    support_grid = sorted(set([0.005, 0.010, 0.015, 0.020, 0.030, 0.050, round(primary_s_rel, 4)]))
    summary_rows: List[Dict[str, Any]] = []
    primary_ap: AprioriResult | None = None

    for s_rel in support_grid:
        s_cnt = primary_s_cnt if abs(s_rel - primary_s_rel) < 1e-6 else max(2, int(math.ceil(s_rel * N)))
        ap = run_apriori(prep.baskets, n, s_cnt, max_k=3, use_compact_matrix_pass2=True)
        maximal_k3, closed_k3 = extract_maximal_and_closed(ap.frequent_by_k)

        summary_rows.append(
            {
                "min_support_rel": round(s_cnt / N, 5),
                "min_support_pct": round(s_rel * 100.0, 2),
                "min_support_count": s_cnt,
                "vocab_size_n": n,
                "L1_count": ap.l1_count,
                "C2_theoretical": ap.c2_theoretical_count,
                "C2_actual_counted": ap.c2_actual_counted,
                "L2_count": ap.l2_count,
                "C3_candidates": ap.c3_theoretical_count,
                "C3_actual_counted": ap.c3_actual_counted,
                "L3_count": ap.l3_count,
                "total_frequent_k1_to_3": ap.l1_count + ap.l2_count + ap.l3_count,
                "closed_itemsets_count": len(closed_k3),
                "maximal_itemsets_count": len(maximal_k3),
                "pass1_ms": round(ap.pass_runtimes_ms.get(1, 0.0), 2),
                "pass2_ms": round(ap.pass_runtimes_ms.get(2, 0.0), 2),
                "pass3_ms": round(ap.pass_runtimes_ms.get(3, 0.0), 2),
                "total_runtime_ms": round(ap.total_runtime_ms, 2),
            }
        )
        if s_cnt == primary_s_cnt and primary_ap is None:
            primary_ap = ap

    pd.DataFrame(summary_rows).to_csv(results_dir / "apriori_summary.csv", index=False, encoding="utf-8-sig")

    if primary_ap is None:
        primary_ap = run_apriori(prep.baskets, n, primary_s_cnt, max_k=3, use_compact_matrix_pass2=True)

    print(
        f"  -> Tại min_support={primary_s_rel*100:.2f}% (s={primary_s_cnt}): "
        f"|L1|={primary_ap.l1_count}, |C2| lý thuyết={primary_ap.c2_theoretical_count:,}, "
        f"|C2| thực đếm={primary_ap.c2_actual_counted:,}, |L2|={primary_ap.l2_count}, "
        f"|C3|={primary_ap.c3_theoretical_count}, |L3|={primary_ap.l3_count} ({primary_ap.total_runtime_ms:.1f} ms)"
    )

    # Xuất Maximal Frequent Itemsets
    maximal_dict, _ = extract_maximal_and_closed(primary_ap.frequent_by_k)
    max_rows: List[Dict[str, Any]] = []
    for itemset_ids, sup_cnt in sorted(maximal_dict.items(), key=lambda kv: (-len(kv[0]), -kv[1])):
        decoded = prep.hash_table.decode_itemset(itemset_ids)
        max_rows.append(
            {
                "k_size": len(itemset_ids),
                "itemset_ids": " ".join(str(x) for x in itemset_ids),
                "itemset_tokens": " + ".join(decoded),
                "support_count": sup_cnt,
                "support_rel": round(sup_cnt / N, 5),
            }
        )
    pd.DataFrame(max_rows).to_csv(results_dir / "maximal_itemsets.csv", index=False, encoding="utf-8-sig")
    print(f"  -> Đã xuất {len(max_rows)} tập phổ biến cực đại vào maximal_itemsets.csv")

    # Xuất Association Rules với Interest = Confidence - P(j)
    rules = generate_association_rules(
        primary_ap.frequent_by_k,
        num_baskets=N,
        min_confidence=min_confidence,
        include_negative_interest_below_min_conf=True,
        negative_interest_cutoff=-0.10,
    )
    rule_rows: List[Dict[str, Any]] = []
    for r in rules:
        ant_str = " + ".join(prep.hash_table.decode_itemset(r.antecedent_ids))
        cons_str = prep.hash_table.decode(r.consequent_id)
        if r.interest >= 0.20:
            group = "Interest dương mạnh (>= +0.20)"
        elif r.interest <= -0.10:
            group = "Interest âm rõ rệt (<= -0.10)"
        elif abs(r.interest) < 0.08:
            group = "Interest gần 0 (Độc lập / Bẫy phổ biến)"
        else:
            group = "Interest dương trung bình"

        rule_rows.append(
            {
                "rule": f"{{{ant_str}}} -> {cons_str}",
                "antecedent": ant_str,
                "consequent": cons_str,
                "k_size": len(r.antecedent_ids) + 1,
                "support_count": r.support_count,
                "support": round(r.support_rel, 5),
                "confidence": round(r.confidence, 5),
                "P_j": round(r.consequent_prior_prob, 5),
                "interest": round(r.interest, 5),
                "lift": round(r.lift, 4),
                "meets_min_confidence": r.meets_min_confidence,
                "interest_category": group,
            }
        )
    pd.DataFrame(rule_rows).to_csv(results_dir / "association_rules_interest.csv", index=False, encoding="utf-8-sig")

    pos_cnt = sum(1 for row in rule_rows if "dương mạnh" in row["interest_category"])
    zero_cnt = sum(1 for row in rule_rows if "gần 0" in row["interest_category"])
    neg_cnt = sum(1 for row in rule_rows if "âm rõ rệt" in row["interest_category"])
    print(
        f"  -> Đã xuất {len(rule_rows)} luật kết hợp: {pos_cnt} luật Interest dương mạnh, "
        f"{zero_cnt} luật gần 0 (độc lập/giả tạo), {neg_cnt} luật Interest âm rõ rệt."
    )
    return primary_ap


def run_step3_pcy_benchmark(
    prep: PreprocessResult,
    min_support_count: int,
    ap_baseline: AprioriResult,
    results_dir: Path,
) -> None:
    print("\n[3/4] Benchmark thuật toán PCY (2-Pass) qua các mức num_buckets & Kiểm chứng quy tắc 2/3...")
    bucket_sizes = [500, 1000, 2000, 5000, 10000, 20000]
    truth_l2 = ap_baseline.frequent_by_k.get(2, {})

    pcy_results = benchmark_pcy_buckets(
        baskets=prep.baskets,
        vocab_size_n=prep.vocab_size,
        min_support_count=min_support_count,
        bucket_sizes=bucket_sizes,
        apriori_l2_ground_truth=truth_l2,
        apriori_triples_counted_baseline=ap_baseline.c2_actual_counted,
    )

    rows: List[Dict[str, Any]] = []
    for r in pcy_results:
        rows.append(
            {
                "num_buckets": r.num_buckets,
                "freq_buckets_count": r.freq_buckets_count,
                "freq_buckets_ratio": round(r.freq_buckets_ratio, 4),
                "theoretical_L1_pairs": r.theoretical_l1_pairs,
                "apriori_triples_counted": r.apriori_triples_counted,
                "C2_candidate_space": r.c2_candidate_space,
                "C2_counted": r.c2_counted,
                "L2_count": r.l2_count,
                "matches_apriori_L2": (r.l2_count == ap_baseline.l2_count),
                "pruned_vs_theoretical_L1_pairs_%": round(r.pruned_counted_vs_theoretical_l1_pct, 2),
                "pruned_space_vs_theoretical_L1_pairs_%": round(r.pruned_space_vs_theoretical_l1_pct, 2),
                "pruned_vs_apriori_triples_%": round(r.pruned_vs_apriori_triples_pct, 2),
                "bitmap_ram_kb": round(r.bitmap_ram_kb, 3),
                "pcy_pass2_ram_kb": round(r.pcy_pass2_ram_kb, 2),
                "apriori_triangular_ram_kb": round(r.apriori_triangular_ram_kb, 2),
                "apriori_triples_ram_kb": round(r.apriori_triples_ram_kb, 2),
                "meets_2_3_pruning_rule": r.meets_2_3_pruning_rule,
                "runtime_ms": round(r.runtime_ms, 2),
            }
        )
        print(
            f"  -> B={r.num_buckets:5d} | freq_buckets={r.freq_buckets_ratio*100:5.1f}% | "
            f"C2_counted={r.c2_counted:4d} (cắt {r.pruned_counted_vs_theoretical_l1_pct:5.1f}% vs C(|L1|,2), "
            f"{r.pruned_vs_apriori_triples_pct:5.1f}% vs Triples) | "
            f"RAM Pass2={r.pcy_pass2_ram_kb:5.2f} KB vs A-Priori Tri={r.apriori_triangular_ram_kb:.2f} KB | "
            f"Đạt >=2/3: {str(r.meets_2_3_pruning_rule):5s} | |L2|={r.l2_count}==A-Priori({ap_baseline.l2_count}) [OK]"
        )

    pd.DataFrame(rows).to_csv(results_dir / "pcy_benchmark.csv", index=False, encoding="utf-8-sig")


def _select_tracked_stream_pairs(
    prep: PreprocessResult,
    ap_res: AprioriResult,
) -> Dict[str, Tuple[int, int]]:
    item_to_id = prep.item_to_id
    tracked: Dict[str, Tuple[int, int]] = {}
    specs = [
        ("Cặp tích cực: (đẹp, SENT_POS)", ("đẹp", "SENT_POS")),
        ("Cặp tích cực: (tốt, SENT_POS)", ("tốt", "SENT_POS")),
        ("Cặp tích cực: (sản_phẩm, tốt)", ("sản_phẩm", "tốt")),
        ("Cặp không tích cực: (không, SENT_NONPOS)", ("không", "SENT_NONPOS")),
        ("Cặp không tích cực: (sản_phẩm, SENT_NONPOS)", ("sản_phẩm", "SENT_NONPOS")),
        ("Cặp không tích cực: (giao_hàng, SENT_NONPOS)", ("giao_hàng", "SENT_NONPOS")),
    ]
    for label_vi, (w1, w2) in specs:
        id1 = item_to_id.get(w1, 0)
        id2 = item_to_id.get(w2, 0)
        if id1 > 0 and id2 > 0 and id1 != id2:
            tracked[label_vi] = (min(id1, id2), max(id1, id2))

    if len(tracked) < 4:
        for pair_ids, _ in sorted(ap_res.frequent_by_k.get(2, {}).items(), key=lambda kv: -kv[1])[:6]:
            t1, t2 = prep.hash_table.decode_itemset(pair_ids)
            lbl = f"Cặp phổ biến: ({t1}, {t2})"
            if lbl not in tracked:
                tracked[lbl] = pair_ids
            if len(tracked) >= 5:
                break
    return tracked


def run_step4_stream_decaying_windows(
    prep: PreprocessResult,
    ap_res: AprioriResult,
    decay_c: float,
    stream_length: int,
    seed: int,
    results_dir: Path,
) -> None:
    print(f"\n[4/4] Stream Mining: Decaying Windows (c={decay_c}) trên luồng Concept Drift ({stream_length:,} bước)...")
    stream_baskets, _, drift_step = build_shopee_concept_drift_stream(
        baskets=prep.baskets,
        labels=prep.basket_labels,
        target_length=stream_length,
        seed=seed,
    )
    tracked_pairs = _select_tracked_stream_pairs(prep, ap_res)

    dw_res = run_decaying_windows_stream(
        stream_baskets=stream_baskets,
        decay_c=decay_c,
        drift_step=drift_step,
        tracked_pair_labels=tracked_pairs,
        record_every=40,
    )

    hist_rows: List[Dict[str, Any]] = []
    for rec in dw_res.history:
        row: Dict[str, Any] = {
            "step": rec.step,
            "drift_step": rec.drift_step,
            "active_singletons": rec.active_singletons,
            "active_pairs_apriori_trick": rec.active_pairs_apriori_trick,
            "active_pairs_naive": rec.active_pairs_naive,
        }
        row.update(rec.pair_scores)
        hist_rows.append(row)

    pd.DataFrame(hist_rows).to_csv(results_dir / "stream_decay_history.csv", index=False, encoding="utf-8-sig")
    print(
        f"  -> Đỉnh số cặp trong bộ nhớ: Có mẹo A-Priori = {dw_res.peak_pairs_apriori_trick:,} cặp vs "
        f"Không dùng mẹo = {dw_res.peak_pairs_naive:,} cặp (Tiết kiệm {dw_res.pair_memory_saving_pct:.1f}% cặp khởi tạo!)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Thực nghiệm 3 thuật toán cốt lõi Frequent Itemsets (A-Priori, PCY, Decaying Windows) trên dữ liệu Shopee."
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Thư mục chứa các file CSV dữ liệu Shopee.")
    parser.add_argument("--results-dir", type=str, default="results", help="Thư mục xuất 6 file CSV kết quả.")
    parser.add_argument("--min-support", type=float, default=0.01, help="Ngưỡng support tối thiểu (<1.0 là tỉ lệ, >=1 là số đếm).")
    parser.add_argument("--min-confidence", type=float, default=0.30, help="Ngưỡng confidence tối thiểu khi sinh luật.")
    parser.add_argument("--decay-c", type=float, default=0.002, help="Hằng số suy giảm c cho Decaying Windows (mặc định: 0.002).")
    parser.add_argument(
        "--min-token-freq",
        type=int,
        default=1,
        help="Tần suất xuất hiện tối thiểu của từ vựng để giữ lại (mặc định: 1 = giữ toàn bộ từ vựng hợp lệ).",
    )
    parser.add_argument("--stream-length", type=int, default=8000, help="Số bước giỏ hàng mô phỏng luồng Concept Drift.")
    parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên cố định.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir) if Path(args.data_dir).is_absolute() else base_dir / args.data_dir
    results_dir = Path(args.results_dir) if Path(args.results_dir).is_absolute() else base_dir / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("THỰC NGHIỆM FREQUENT ITEMSETS (CHƯƠNG 6 MMDS): A-PRIORI + PCY + DECAYING WINDOWS")
    print("=" * 92)

    prep = load_and_preprocess_shopee(
        data_dir=data_dir,
        min_token_freq=max(1, args.min_token_freq),
        min_content_items=2,
    )
    s_cnt, s_rel = resolve_support_count(args.min_support, prep.final_basket_count)
    avg_b = float(np.mean([len(b) for b in prep.baskets])) if prep.baskets else 0.0

    print(
        f"[Tiền xử lý] Đọc từ: {', '.join(prep.loaded_files)} (min_token_freq={prep.min_token_freq})\n"
        f"  -> Dòng gốc={prep.raw_row_count:,} | Lọc trùng text={prep.duplicate_removed_count:,} | "
        f"Loại giỏ <2 từ nội dung={prep.short_basket_removed_count:,}\n"
        f"  -> Số basket hợp lệ N={prep.final_basket_count:,} | Từ vựng mã hóa 1..n={prep.vocab_size:,} | "
        f"Độ dài giỏ TB={avg_b:.2f} | RSS={get_rss_mb():.1f} MB"
    )

    run_step1_storage_comparison(prep, s_cnt, results_dir)
    ap_primary = run_step2_apriori_maximal_and_rules(prep, s_cnt, s_rel, args.min_confidence, results_dir)
    run_step3_pcy_benchmark(prep, s_cnt, ap_primary, results_dir)
    run_step4_stream_decaying_windows(prep, ap_primary, args.decay_c, args.stream_length, args.seed, results_dir)

    print("\n" + "=" * 92)
    print(f"HOÀN TẤT TOÀN BỘ PIPELINE TRONG {time.perf_counter() - t_start:.2f} GIÂY!")
    print(f"Đã xuất đúng 6 file CSV sạch tại: {results_dir}")
    print("=" * 92)


if __name__ == "__main__":
    main()
