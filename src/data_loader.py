"""Module đọc dữ liệu gốc cho đồ án phân tích Steam Games."""

from pathlib import Path
import pandas as pd

# File CSV gốc có 40 giá trị mỗi dòng nhưng dòng tiêu đề bị dính 'DiscountDLC count' (chỉ còn 39 cột).
# Khai báo lại danh sách 40 tên cột chuẩn để đọc đúng vị trí dữ liệu.
CORRECTED_COLUMNS = [
    'AppID', 'Name', 'Release date', 'Estimated owners', 'Peak CCU',
    'Required age', 'Price', 'Discount', 'DLC count', 'About the game',
    'Supported languages', 'Full audio languages', 'Reviews', 'Header image',
    'Website', 'Support url', 'Support email', 'Windows', 'Mac', 'Linux',
    'Metacritic score', 'Metacritic url', 'User score', 'Positive',
    'Negative', 'Score rank', 'Achievements', 'Recommendations', 'Notes',
    'Average playtime forever', 'Average playtime two weeks',
    'Median playtime forever', 'Median playtime two weeks', 'Developers',
    'Publishers', 'Categories', 'Genres', 'Tags', 'Screenshots', 'Movies'
]


def find_data_file(filename='games.csv'):
    """Tìm đường dẫn file dữ liệu từ thư mục gốc hoặc thư mục notebooks."""
    candidates = [
        Path(filename),
        Path('data') / filename,
        Path('data') / 'raw' / filename,
        Path('..') / 'data' / filename,
        Path('..') / 'data' / 'raw' / filename,
        Path('SteamGameAnalyst') / 'data' / filename,
        Path('SteamGameAnalyst') / 'data' / 'raw' / filename,
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return str(path.resolve())
    raise FileNotFoundError(f"Không tìm thấy file '{filename}' trong thư mục data/.")


def load_steam_raw_data(data_path=None, nrows=None):
    """Đọc file games.csv với danh sách 40 cột đã sửa lệch header."""
    if data_path is None:
        data_path = find_data_file('games.csv')

    print(f"Đang đọc dữ liệu từ: {data_path}")
    df = pd.read_csv(
        data_path,
        names=CORRECTED_COLUMNS,
        header=0,
        nrows=nrows,
        low_memory=False,
        encoding='utf-8'
    )
    assert df['AppID'].notna().all(), "Lỗi: Cột AppID bị thiếu, kiểm tra lại cấu trúc cột CSV."
    print(f"Đã tải {len(df):,} dòng và {df.shape[1]} cột.")
    return df
