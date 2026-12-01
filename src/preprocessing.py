"""Các hàm làm sạch dữ liệu, kiểm tra số dòng và tạo biến mới."""

import re
import numpy as np
import pandas as pd

# Bộ cột dùng để kiểm tra game bị nhân bản thành nhiều AppID khác nhau
GAME_IDENTITY_KEY = ['Name', 'Release date', 'Developers', 'Price']


def filter_with_audit(df, condition, step_name):
    """Lọc DataFrame theo điều kiện và in số dòng trước/sau khi lọc."""
    n_before = len(df)
    filtered_df = df[condition].copy()
    n_after = len(filtered_df)
    n_dropped = n_before - n_after

    print(f"[Kiểm tra dữ liệu] {step_name}")
    if n_before == 0:
        print("  DataFrame đầu vào rỗng (0 dòng).\n")
        return filtered_df

    pct_dropped = n_dropped / n_before * 100
    pct_retained = n_after / n_before * 100
    print(f"  Số dòng trước khi lọc : {n_before:,}")
    print(f"  Số dòng sau khi lọc   : {n_after:,} (giữ lại {pct_retained:.2f}%)")
    print(f"  Số dòng đã loại bỏ    : {n_dropped:,} ({pct_dropped:.2f}%)\n")
    return filtered_df


def drop_columns_with_audit(df, cols, reason):
    """Xóa các cột không cần thiết và in tỷ lệ khuyết của từng cột."""
    valid_cols = [c for c in cols if c in df.columns]
    print(f"[Kiểm tra dữ liệu] Xóa cột ({reason})")
    print(f"  Kích thước trước: {df.shape}")
    for c in valid_cols:
        null_pct = df[c].isna().mean() * 100
        print(f"  - {c:<22}: khuyết {null_pct:6.2f}%")
    out = df.drop(columns=valid_cols)
    print(f"  Kích thước sau  : {out.shape} (đã bỏ {len(valid_cols)} cột)\n")
    return out


def parse_owner_midpoint(owner_series):
    """Chuyển chuỗi khoảng sở hữu (ví dụ '20000 - 50000') thành trung điểm số (35000)."""
    def parse_one(val):
        if pd.isna(val) or not isinstance(val, str):
            return np.nan
        nums = re.findall(r'\d+', val.replace(',', ''))
        if len(nums) == 2:
            low = int(nums[0])
            high = int(nums[1])
            if low == 0 and high == 0:
                return np.nan
            return (low + high) / 2.0
        if len(nums) == 1:
            return float(nums[0])
        return np.nan

    return owner_series.apply(parse_one)


def clean_steam_types(df):
    """Chuyển đổi kiểu dữ liệu số, ngày tháng và xử lý giá trị 0 mang nghĩa thiếu."""
    clean_df = df.copy()

    numeric_cols = [
        'Price', 'Discount', 'DLC count', 'Required age', 'Peak CCU',
        'Metacritic score', 'User score', 'Positive', 'Negative',
        'Achievements', 'Recommendations', 'Average playtime forever',
        'Median playtime forever'
    ]
    for col in numeric_cols:
        if col in clean_df.columns:
            clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce').fillna(0)

    # Điểm bằng 0 ở Metacritic và User score nghĩa là chưa có đánh giá -> đổi thành NaN
    for score_col in ['Metacritic score', 'User score']:
        if score_col in clean_df.columns:
            clean_df[score_col] = clean_df[score_col].replace(0, np.nan)

    if 'Release date' in clean_df.columns:
        clean_df['Parsed_Release_Date'] = pd.to_datetime(clean_df['Release date'], errors='coerce')

    return clean_df


def count_words(text):
    """Đếm số từ trong phần mô tả game; trả về NaN nếu chuỗi rỗng."""
    if pd.isna(text):
        return np.nan
    clean_text = str(text).strip()
    if clean_text == '':
        return np.nan
    return len(clean_text.split())


def count_supported_languages(val):
    """Đếm số ngôn ngữ hỗ trợ từ chuỗi dạng "['English', 'French']"; trả về NaN nếu thiếu."""
    if pd.isna(val):
        return np.nan
    text = str(val).strip()
    if text in ('', '[]'):
        return np.nan
    items = re.findall(r"'([^']*)'", text)
    if len(items) > 0:
        return len(items)
    return 1


def extract_derived_features(df):
    """Tạo các cột đặc trưng mới phục vụ phân tích Q1-Q6."""
    out = df.copy()

    # 1. Biến thời gian
    if 'Parsed_Release_Date' in out.columns:
        out['Release_Year'] = out['Parsed_Release_Date'].dt.year
        out['Release_Month'] = out['Parsed_Release_Date'].dt.month
        out['Release_Quarter'] = out['Parsed_Release_Date'].dt.to_period('Q').astype(str)

    # 2. Biến giá bán và DLC
    out['Is_Free'] = out['Price'] == 0.0
    out['Has_DLC'] = out['DLC count'] > 0
    out['Price_Outlier'] = out['Price'] > 100.0
    out['Log_Price'] = np.log1p(out['Price'])
    out['Price_Tier'] = pd.cut(
        out['Price'],
        bins=[-0.01, 0, 9.99, 29.99, float('inf')],
        labels=['Free', 'Budget (<$10)', 'Mid-tier ($10-$30)', 'Premium (>$30)']
    )

    # 3. Biến đánh giá của người chơi
    out['Total_Reviews'] = out['Positive'] + out['Negative']
    out['Positive_Review_Ratio'] = np.where(
        out['Total_Reviews'] > 0,
        out['Positive'] / out['Total_Reviews'],
        np.nan
    )

    # 4. Thời gian chơi (0 phút trên SteamSpy là chưa đo được -> gán NaN)
    out['Has_Playtime_Data'] = out['Median playtime forever'] > 0
    out['Playtime_Hours'] = np.where(
        out['Median playtime forever'] > 0,
        out['Median playtime forever'] / 60.0,
        np.nan
    )

    # 5. Số nền tảng hệ điều hành hỗ trợ
    out['Platform_Count'] = (
        out['Windows'].astype(int) + out['Mac'].astype(int) + out['Linux'].astype(int)
    )
    out['Platform_Category'] = np.select(
        [out['Platform_Count'] == 1, out['Platform_Count'] == 2, out['Platform_Count'] == 3],
        ['Single-Platform', 'Dual-Platform', 'All-Three Platforms'],
        default='Unknown'
    )

    # 6. Ước tính số người sở hữu (Owners)
    if 'Estimated owners' in out.columns:
        out['Estimated_Owners_Midpoint'] = parse_owner_midpoint(out['Estimated owners'])
        out['Has_Owner_Data'] = out['Estimated_Owners_Midpoint'].notna()

    # 7. Độ dài mô tả, số ngôn ngữ và cờ bản chơi thử (Demo/Playtest/Beta)
    if 'About the game' in out.columns:
        out['Description_Word_Count'] = out['About the game'].apply(count_words)

    if 'Supported languages' in out.columns:
        out['Language_Count'] = out['Supported languages'].apply(count_supported_languages)

    if 'Name' in out.columns:
        out['Is_Demo_Like'] = out['Name'].astype(str).str.contains(
            r'\b(?:demo|playtest|beta)\b', case=False, na=False
        )

    return out
