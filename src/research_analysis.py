"""Các hàm hỗ trợ đếm ngôn ngữ và tính Bootstrap phân tầng cho Câu 4."""

import ast
import re
import numpy as np
import pandas as pd


def parse_language_count(value, empty_list_is_zero=False):
    """Đếm số ngôn ngữ duy nhất trong chuỗi danh sách của Steam.

    - Với Supported languages: '[]' nghĩa là thiếu thông tin -> trả về NaN.
    - Với Full audio languages: '[]' nghĩa là không có lồng tiếng -> trả về 0 (khi empty_list_is_zero=True).
    """
    if pd.isna(value):
        return np.nan

    text = str(value).strip()
    if text == '' or text.lower() in ('nan', 'none', 'null'):
        return np.nan

    try:
        items = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        if text.startswith('['):
            return np.nan
        items = text.split(',')

    if not isinstance(items, (list, tuple)):
        return np.nan

    # Làm sạch thẻ HTML hoặc dấu * ghi chú trên Steam rồi đưa về chữ thường
    cleaned = set()
    for item in items:
        name = re.sub(r'<[^>]+>|\*', '', str(item)).strip().lower()
        if name != '':
            cleaned.add(name)

    if len(cleaned) == 0:
        return 0 if empty_list_is_zero else np.nan
    return len(cleaned)


def bootstrap_contrast(data, group_col, outcome, strata=(), n_resamples=500, min_n=5, seed=42):
    """Tính chênh lệch trung bình (Nhóm True trừ Nhóm False) có phân tầng và khoảng tin cậy Bootstrap 95%."""
    needed_cols = [group_col, outcome] + list(strata)
    work = data[needed_cols].dropna().copy()

    # Tách dữ liệu theo các tầng chung (ví dụ cùng Price_Tier và cùng Release_Year)
    if len(strata) > 0:
        grouped = work.groupby(list(strata), observed=True)
    else:
        grouped = [(None, work)]

    valid_strata = []
    for _, part in grouped:
        treated = part.loc[part[group_col] == True, outcome].to_numpy(dtype=float)
        control = part.loc[part[group_col] == False, outcome].to_numpy(dtype=float)
        if len(treated) >= min_n and len(control) >= min_n:
            valid_strata.append((treated, control))

    n_treated = sum(len(t) for t, _ in valid_strata)
    n_control = sum(len(c) for _, c in valid_strata)
    total_matched = n_treated + n_control

    if total_matched == 0:
        return {
            'N_Treated': 0, 'N_Control': 0, 'Coverage': 0.0,
            'Estimate': np.nan, 'CI_Low': np.nan, 'CI_High': np.nan
        }

    # Tính chênh lệch trung bình có trọng số theo quy mô từng tầng
    estimate = 0.0
    weights = []
    for treated, control in valid_strata:
        w = (len(treated) + len(control)) / total_matched
        weights.append(w)
        estimate += w * (treated.mean() - control.mean())

    # Lấy mẫu lại Bootstrap để tìm khoảng tin cậy 95%
    if n_resamples <= 0:
        return {
            'N_Treated': n_treated, 'N_Control': n_control,
            'Coverage': total_matched / len(work),
            'Estimate': estimate, 'CI_Low': np.nan, 'CI_High': np.nan
        }

    rng = np.random.default_rng(seed)
    boot_diffs = np.zeros(n_resamples)
    for (treated, control), w in zip(valid_strata, weights):
        idx_t = rng.integers(0, len(treated), size=(n_resamples, len(treated)))
        idx_c = rng.integers(0, len(control), size=(n_resamples, len(control)))
        diff_means = treated[idx_t].mean(axis=1) - control[idx_c].mean(axis=1)
        boot_diffs += w * diff_means

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        'N_Treated': n_treated,
        'N_Control': n_control,
        'Coverage': total_matched / len(work),
        'Estimate': float(estimate),
        'CI_Low': float(ci_low),
        'CI_High': float(ci_high)
    }
