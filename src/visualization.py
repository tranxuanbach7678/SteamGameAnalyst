"""Các hàm thiết lập giao diện biểu đồ dùng chung."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def setup_plot_theme():
    """Thiết lập phông chữ và lưới mặc định cho biểu đồ."""
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10.5


def annotate_bars(ax, fmt='{:.1f}', padding=3, orient='v'):
    """Ghi giá trị số lên đầu mỗi cột (dọc 'v' hoặc ngang 'h') của biểu đồ cột."""
    for bar in ax.patches:
        val = bar.get_width() if orient == 'h' else bar.get_height()
        if not (pd.notna(val) and abs(val) > 0.001):
            continue
        pos = (
            (val, bar.get_y() + bar.get_height() / 2.0)
            if orient == 'h'
            else (bar.get_x() + bar.get_width() / 2.0, val)
        )
        ax.annotate(
            fmt.format(val),
            pos,
            ha='left' if orient == 'h' else 'center',
            va='center' if orient == 'h' else 'bottom',
            xytext=(padding, 0) if orient == 'h' else (0, padding),
            textcoords='offset points',
            fontsize=9
        )
