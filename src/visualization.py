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


def annotate_bars(ax, fmt='{:.1f}', padding=3):
    """Ghi giá trị số lên trên đầu mỗi cột của biểu đồ cột."""
    for bar in ax.patches:
        height = bar.get_height()
        if pd.notna(height) and abs(height) > 0.001:
            x_pos = bar.get_x() + bar.get_width() / 2.0
            ax.annotate(
                fmt.format(height),
                (x_pos, height),
                ha='center',
                va='bottom',
                xytext=(0, padding),
                textcoords='offset points',
                fontsize=9
            )
