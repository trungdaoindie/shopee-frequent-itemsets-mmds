"""
Kịch bản tự động vẽ bộ 3 biểu đồ PNG sắc nét (300 DPI, nhãn tiếng Việt chuẩn xác)
=================================================================================
Đọc các file CSV từ `results/` và xuất đúng 3 biểu đồ cốt lõi vào `figures/`:
  1. 01_storage_triangular_vs_triples.png
  2. 02_pcy_vs_apriori_pruning.png
  3. 03_decaying_windows_drift.png

Cách chạy:
    python plot_charts.py --results-dir results --figures-dir figures
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def setup_vietnamese_style() -> str:
    sns.set_theme(style="whitegrid", context="notebook")
    candidates = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans", "Liberation Sans"]
    installed = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in installed), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [chosen, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.8,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 9.0,
        }
    )
    return chosen


def plot_01_storage_triangular_vs_triples(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "storage_comparison.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8))

    stages_short = [
        f"Pass 1: Toàn tập từ vựng\n(n = {int(df.iloc[0]['num_items_n']):,} items)",
        f"Pass 2: Sau lọc L1 A-Priori\n(m = {int(df.iloc[1]['num_items_n']):,} items)",
    ]
    x = np.arange(len(df))
    w = 0.34

    b_tri = ax1.bar(
        x - w / 2,
        df["triangular_ram_mb"],
        w,
        label="Triangular-Matrix (4 bytes × C(n,2))",
        color="#d62728",
        edgecolor="black",
    )
    b_trp = ax1.bar(
        x + w / 2,
        df["triples_ram_mb"],
        w,
        label="Triples Method ([i, j, c] = 12 bytes/cặp)",
        color="#1f77b4",
        edgecolor="black",
    )
    ax1.set_yscale("log")
    ax1.set_ylim(top=df[["triangular_ram_mb", "triples_ram_mb"]].max().max() * 3.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages_short)
    ax1.set_title("A. So sánh Dung lượng RAM Lý thuyết (MB - Thang Log)")
    ax1.set_ylabel("Dung lượng bộ nhớ (MB - Log scale)")
    ax1.legend(loc="upper right", frameon=True)

    for bars in (b_tri, b_trp):
        for bar in bars:
            val = bar.get_height()
            ax1.annotate(
                f"{val:.3f} MB",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=8.8,
                fontweight="bold",
            )

    densities_pct = df["pair_density_pct"].values
    colors_d = ["#1f77b4" if d < 33.333 else "#d62728" for d in densities_pct]
    bars_d = ax2.bar(x, densities_pct, width=0.45, color=colors_d, edgecolor="black")
    ax2.axhline(
        100.0 / 3.0,
        color="#2ca02c",
        linestyle="--",
        linewidth=2.2,
        label="Ngưỡng mật độ hòa vốn 1/3 (33.33%)",
    )
    ax2.set_ylim(0, max(105.0, densities_pct.max() * 1.22))
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages_short)
    ax2.set_title("B. Kiểm chứng Ngưỡng Mật độ Cặp 1/3 (Density = P_obs / C(n,2))")
    ax2.set_ylabel("Mật độ cặp thực tế xuất hiện (%)")
    ax2.legend(loc="upper left", frameon=True)

    for bar in bars_d:
        val = bar.get_height()
        winner = "Triples tối ưu (< 33.3%)" if val < 33.333 else "Triangular tối ưu (> 33.3%)"
        ax2.annotate(
            f"{val:.2f}%\n({winner})",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
        )

    fig.suptitle(
        "So sánh Bộ nhớ RAM: Triangular-Matrix vs Triples Method (MMDS Mục 6.2.2)",
        fontsize=14.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "01_storage_triangular_vs_triples.png", bbox_inches="tight")
    plt.close(fig)


def plot_02_pcy_vs_apriori_pruning(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "pcy_benchmark.csv").sort_values("num_buckets").reset_index(drop=True)
    theo_l1_pairs = int(df["theoretical_L1_pairs"].iloc[0])
    ap_triples_cnt = int(df["apriori_triples_counted"].iloc[0])
    rule_2_3_pair_limit = theo_l1_pairs / 3.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.9))

    # Panel A: Số lượng cặp ứng viên |C2| theo num_buckets
    ax1.axhline(
        theo_l1_pairs,
        color="#333333",
        linestyle=":",
        linewidth=2.0,
        label=f"A-Priori Không gian cặp C(|L1|,2) = {theo_l1_pairs:,}",
    )
    ax1.axhline(
        ap_triples_cnt,
        color="#7f7f7f",
        linestyle="-.",
        linewidth=1.7,
        label=f"A-Priori Số cặp thực đếm (Triples) = {ap_triples_cnt:,}",
    )
    ax1.axhline(
        rule_2_3_pair_limit,
        color="#ff7f0e",
        linestyle="--",
        linewidth=2.1,
        label=f"Ngưỡng tiết kiệm RAM 1/3·C(|L1|,2) = {int(rule_2_3_pair_limit):,}",
    )
    ax1.plot(
        df["num_buckets"],
        df["C2_counted"],
        "o-",
        color="#1f77b4",
        linewidth=2.5,
        markersize=7.5,
        label="PCY Số cặp ứng viên thực đếm |C2_counted|",
    )

    for row in df.itertuples():
        y_off = -14 if abs(row.C2_counted - rule_2_3_pair_limit) < 400 else 7
        ax1.annotate(
            f"{int(row.C2_counted):,}",
            xy=(row.num_buckets, row.C2_counted),
            xytext=(0, y_off),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#0d47a1",
        )

    ax1.set_xscale("log")
    ax1.set_xticks(df["num_buckets"].tolist())
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_ylim(0, theo_l1_pairs * 1.24)
    ax1.set_title("A. Số cặp ứng viên |C2| của PCY so với A-Priori theo Số Bucket")
    ax1.set_xlabel("Số lượng Bucket của bảng băm PCY (num_buckets - Thang Log)")
    ax1.set_ylabel("Số lượng cặp ứng viên |C2|")
    ax1.legend(loc="upper right", fontsize=8.4, frameon=True)

    # Panel B: Tỉ lệ % cắt tỉa và đường tham chiếu 66.7% (ngưỡng quy tắc 2/3)
    ax2.axhline(
        66.67,
        color="#ff7f0e",
        linestyle="--",
        linewidth=2.2,
        label="Ngưỡng tham chiếu 66,7% (Quy tắc 2/3 bắt đầu tiết kiệm RAM)",
    )
    ax2.plot(
        df["num_buckets"],
        df["pruned_vs_theoretical_L1_pairs_%"],
        "o-",
        color="#2ca02c",
        linewidth=2.5,
        markersize=7.5,
        label="% Cắt tỉa của PCY so với C(|L1|, 2)",
    )
    ax2.plot(
        df["num_buckets"],
        df["freq_buckets_ratio"] * 100.0,
        "s--",
        color="#d62728",
        linewidth=2.0,
        markersize=6.5,
        label="Tỉ lệ Bucket phổ biến trong Bitmap (%)",
    )

    # Chú thích điểm đầu tiên PCY vượt ngưỡng 66.7% ở vùng trắng góc phải dưới
    passed_df = df[df["meets_2_3_pruning_rule"]]
    if not passed_df.empty:
        first_ok = passed_df.iloc[0]
        pct_ok = float(first_ok["pruned_vs_theoretical_L1_pairs_%"])
        ax2.annotate(
            f"Đạt quy tắc >= 2/3 từ B={int(first_ok['num_buckets']):,}\n"
            f"(Cắt {pct_ok:.1f}% -> RAM={first_ok['pcy_pass2_ram_kb']:.1f} KB < {first_ok['apriori_triangular_ram_kb']:.1f} KB)",
            xy=(first_ok["num_buckets"], pct_ok),
            xytext=(first_ok["num_buckets"] * 0.78, 36.0),
            arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.6),
            fontsize=8.3,
            fontweight="bold",
            color="#1b5e20",
            bbox=dict(boxstyle="round,pad=0.35", fc="#e8f5e9", ec="#1b5e20"),
        )

    ax2.set_xscale("log")
    ax2.set_xticks(df["num_buckets"].tolist())
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_ylim(-5, 126)
    ax2.set_title("B. Tỉ lệ Cắt tỉa |C2| của PCY (%) & Điểm Đạt Quy tắc 2/3 (66,7%)")
    ax2.set_xlabel("Số lượng Bucket của bảng băm PCY (num_buckets - Thang Log)")
    ax2.set_ylabel("Tỉ lệ phần trăm (%)")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Hiệu quả Cắt tỉa Cặp ứng viên của Thuật toán PCY (2-Pass) so với A-Priori (MMDS Mục 6.3.1)",
        fontsize=14.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "02_pcy_vs_apriori_pruning.png", bbox_inches="tight")
    plt.close(fig)


def plot_03_decaying_windows_drift(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "stream_decay_history.csv")
    if df.empty:
        return

    drift_step = int(df["drift_step"].iloc[0])
    max_step = int(df["step"].max())

    reserved = {
        "step",
        "drift_step",
        "active_singletons",
        "active_pairs_apriori_trick",
        "active_pairs_naive",
    }
    pair_cols: List[str] = [c for c in df.columns if c not in reserved]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.9), gridspec_kw={"width_ratios": [1.22, 0.95]})

    palette = ["#17becf", "#2ca02c", "#1f77b4", "#d62728", "#ff7f0e", "#9467bd"]
    for idx, col in enumerate(pair_cols):
        ls = "--" if "không tích cực" in col.lower() else "-"
        ax1.plot(
            df["step"],
            df[col],
            linewidth=2.2,
            linestyle=ls,
            color=palette[idx % len(palette)],
            label=col,
        )

    ax1.axvline(drift_step, color="black", linestyle=":", linewidth=1.8)
    y_top = max(1.0, ax1.get_ylim()[1] * 1.16)
    ax1.set_ylim(0, y_top)
    ax1.text(
        drift_step * 0.48,
        y_top * 0.91,
        "Nửa đầu: Vận hành ổn định\n(Ưu thế Review Tích cực SENT_POS)",
        ha="center",
        fontsize=8.9,
        fontweight="bold",
        color="#1b5e20",
    )
    ax1.text(
        (drift_step + max_step) * 0.52,
        y_top * 0.91,
        "Nửa sau: Concept Drift (Sự cố Sale)\n(Tăng mạnh Review SENT_NONPOS)",
        ha="center",
        fontsize=8.9,
        fontweight="bold",
        color="#b71c1c",
    )
    ax1.set_title("A. Đường Biến thiên Decaying Score theo Thời gian trên Luồng Concept Drift")
    ax1.set_xlabel("Bước thời gian giỏ hàng trong luồng (Stream Step t)")
    ax1.set_ylabel("Điểm suy giảm hàm mũ Decaying Score")
    ax1.legend(loc="center left", fontsize=8.2, frameon=True)

    ax2.plot(
        df["step"],
        df["active_pairs_naive"],
        color="#d62728",
        linewidth=2.1,
        label="Không dùng mẹo A-Priori (Khởi tạo mọi cặp mới = 1.0)",
    )
    ax2.plot(
        df["step"],
        df["active_pairs_apriori_trick"],
        color="#1f77b4",
        linewidth=2.3,
        label="Có mẹo A-Priori (Chỉ khởi tạo khi 2 item đơn đang sống)",
    )
    ax2.plot(
        df["step"],
        df["active_singletons"],
        color="#2ca02c",
        linestyle="--",
        linewidth=1.8,
        label="Số lượng Item đơn đang theo dõi (Score >= 0.5)",
    )
    ax2.axvline(drift_step, color="black", linestyle=":", linewidth=1.4)
    ax2.set_ylim(0, df["active_pairs_naive"].max() * 1.22)
    ax2.set_title("B. Số lượng Cặp đang Theo dõi trong RAM (Score >= 0.5)")
    ax2.set_xlabel("Bước thời gian giỏ hàng trong luồng (Stream Step t)")
    ax2.set_ylabel("Số lượng phần tử lưu trong bộ nhớ")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Khai phá Luồng Đánh giá Shopee bằng Thuật toán Decaying Windows (MMDS Mục 6.5.2)",
        fontsize=14.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "03_decaying_windows_drift.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ bộ 3 biểu đồ PNG 300-DPI cho thực nghiệm Frequent Itemsets.")
    parser.add_argument("--results-dir", type=str, default="results", help="Thư mục chứa 6 file CSV kết quả.")
    parser.add_argument("--figures-dir", type=str, default="figures", help="Thư mục xuất 3 file ảnh PNG.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    results_dir = Path(args.results_dir) if Path(args.results_dir).is_absolute() else base_dir / args.results_dir
    figures_dir = Path(args.figures_dir) if Path(args.figures_dir).is_absolute() else base_dir / args.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    chosen_font = setup_vietnamese_style()
    print(f"[Plot Charts] Font tiếng Việt đang dùng: '{chosen_font}'")

    plot_01_storage_triangular_vs_triples(results_dir, figures_dir)
    print("  -> Đã xuất: 01_storage_triangular_vs_triples.png")

    plot_02_pcy_vs_apriori_pruning(results_dir, figures_dir)
    print("  -> Đã xuất: 02_pcy_vs_apriori_pruning.png")

    plot_03_decaying_windows_drift(results_dir, figures_dir)
    print("  -> Đã xuất: 03_decaying_windows_drift.png")

    print(f"[Hoàn tất] Đã lưu đúng 3 biểu đồ 300-DPI tại: {figures_dir}")


if __name__ == "__main__":
    main()
