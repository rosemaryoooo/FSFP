import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


# =========================
# ===== 用户可改参数 =====
# =========================

# 中间表目录（来自 build_middle）
MIDDLE_DIR = Path("output/middle")

# 每个股票单独输出的目录
PART_DIR = Path("output/fsfp_parts")

# 汇总输出文件
OUTPUT_FILE = Path("FSFP_result_w.csv")

# 频率：'D' 日度 | 'M' 月度(月末) | 'Q' 季度(季末) | 'A' 年度(年末)
FREQ = "W"

# 滚动窗口长度（天）
WINDOW_DAYS = 365

# 日度是否用完整日历（True=每天都有；False=只在有新闻的日子）
USE_CALENDAR_DAILY = True

# 评估日期是否往“最后一条新闻日”之后延伸（天数）
# 你要“往后30天都反映窗口影响”，就设为 WINDOW_DAYS
EXTEND_DAYS_AFTER_LAST = 360

# 股票级并发线程数
MAX_WORKERS_STOCK = 8


# =========================
# ===== 固定配置区 =====
# =========================

FIRMS_BY_YEAR = {
    2001: 1166, 2002: 1223, 2003: 1293, 2004: 1379, 2005: 1374,
    2006: 1457, 2007: 1571, 2008: 1625, 2009: 1774, 2010: 2128,
    2011: 2366, 2012: 2494, 2013: 2543, 2014: 2652, 2015: 2842,
    2016: 3136, 2017: 3512, 2018: 3607, 2019: 3814, 2020: 4264,
    2021: 4847, 2022: 5146, 2023: 5346, 2024: 5392,
}
DEFAULT_TOTAL_FIRMS = 5000
REQUIRED_COLS = {"date", "is_fraud", "K", "company_count"}


# =========================
# ===== 工具函数 =====
# =========================

def generate_eval_dates(df: pd.DataFrame):
    """
    生成评估日期序列：
    - 基于数据最早日 min_day
    - 基于数据最晚日 max_day，并向后延伸 EXTEND_DAYS_AFTER_LAST 天（可为0）
    """
    min_day = df["date"].min().normalize()
    max_day = df["date"].max().normalize()

    if EXTEND_DAYS_AFTER_LAST and EXTEND_DAYS_AFTER_LAST > 0:
        max_day = max_day + pd.Timedelta(days=int(EXTEND_DAYS_AFTER_LAST))

    if FREQ == "D":
        if USE_CALENDAR_DAILY:
            return pd.date_range(min_day, max_day, freq="D")
        else:
            # 只在“有新闻的日子”评估时，向后延伸没有意义，这里保持原逻辑
            return pd.DatetimeIndex(df["date"].dt.normalize().drop_duplicates().sort_values())

    if FREQ == "M":
        return pd.date_range(min_day, max_day, freq="M")
    if FREQ == "Q":
        return pd.date_range(min_day, max_day, freq="Q")
    if FREQ == "A":
        return pd.date_range(min_day, max_day, freq="A")
    if FREQ == "W":
        return pd.date_range(min_day, max_day, freq="W-FRI")

    raise ValueError(f"不支持的 FREQ={FREQ}")


def load_middle_csv(path: Path) -> pd.DataFrame | None:
    """
    读取 middle/<stock>.csv 并做基础清洗。
    注意：这里不再过滤 company_not_in_title（你要求去掉过滤）。
    """
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as e:
        print(f"[跳过] {path.name}: 读取失败 ({e})")
        return None

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        print(f"[跳过] {path.name}: 缺列 {missing}")
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    if df.empty:
        return None

    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int)
    df["K"] = pd.to_numeric(df["K"], errors="coerce").fillna(0.0).astype(float)
    df["company_count"] = pd.to_numeric(df["company_count"], errors="coerce").fillna(0.0).astype(float)

    return df.sort_values("date").reset_index(drop=True)


# =========================
# ===== 核心计算 =====
# =========================

def compute_fsfp_for_one_stock(df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["total_firms"] = df["year"].map(FIRMS_BY_YEAR).fillna(DEFAULT_TOTAL_FIRMS).astype(float)

    df["company_mentions"] = df["company_count"].clip(lower=1)
    df["IIF"] = df["total_firms"] / df["company_mentions"]

    # 只有 is_fraud=1 才会有贡献；否则 weighted=0
    df["weighted"] = df["K"] * df["IIF"] * df["is_fraud"]

    eval_dates = generate_eval_dates(df)

    rows = []
    for end in eval_dates:
        start = end - pd.Timedelta(days=WINDOW_DAYS)

        # 窗口：(start, end]  —— 保持你原始定义
        # 如果你希望 end=t0+30 时仍然包含 t0，可把 > 改成 >=
        in_window = (df["date"] > start) & (df["date"] <= end)

        Nit = int(in_window.sum())
        if Nit == 0:
            FSFP = 0.0
            Mit = 0
            weighted_sum = 0.0
        else:
            Mit = int(df.loc[in_window, "is_fraud"].sum())
            weighted_sum = float(df.loc[in_window, "weighted"].sum())
            FSFP = weighted_sum / Nit

        rows.append({
            "stock_code": stock_code,
            "date": end.strftime("%Y-%m-%d"),
            "freq": FREQ,
            "window_days": WINDOW_DAYS,
            "FSFP": FSFP,
            "Nit_window": Nit,
            "Mit_window": Mit,
            "weighted_sum": weighted_sum,
            "window_start": (start + pd.Timedelta(microseconds=1)).strftime("%Y-%m-%d"),
            "window_end": end.strftime("%Y-%m-%d"),
        })

    return pd.DataFrame(rows)


# =========================
# ===== 并发计算 + 分文件输出 =====
# =========================

def _process_one_file(f: Path) -> tuple[str, bool, str]:
    stock_code = f.stem
    df = load_middle_csv(f)
    if df is None:
        return stock_code, False, f"[跳过] {stock_code}: middle 不可用/为空"

    out_df = compute_fsfp_for_one_stock(df, stock_code)

    part_path = PART_DIR / f"{stock_code}.csv"
    out_df.to_csv(part_path, index=False, encoding="utf-8-sig")
    return stock_code, True, f"[完成] {stock_code}: part={part_path.name}, rows={len(out_df)}"


# =========================
# ===== 汇总（过滤 FSFP==0 不记录）=====
# =========================

def merge_parts_to_one():
    part_files = sorted([p for p in PART_DIR.iterdir() if p.suffix.lower() == ".csv"])
    if not part_files:
        print("[提示] 没有 part 文件可汇总。")
        return

    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    wrote_header = False
    kept_rows = 0

    for p in part_files:
        try:
            df = pd.read_csv(p, encoding="utf-8-sig")
        except Exception as e:
            print(f"[跳过] part 读取失败 {p.name}: {e}")
            continue

        if "FSFP" not in df.columns:
            print(f"[跳过] {p.name}: 缺 FSFP 列")
            continue

        df["FSFP"] = pd.to_numeric(df["FSFP"], errors="coerce").fillna(0.0)

        # 关键：FSFP==0 不记录（严格等于 0）
        df = df[df["FSFP"] != 0.0].copy()
        if df.empty:
            continue

        df.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig",
            mode="a",
            header=not wrote_header,
        )
        wrote_header = True
        kept_rows += len(df)

    if not wrote_header:
        print("✅ 汇总完成：但所有行 FSFP 都为 0（或全部被过滤），未生成有效输出。")
        return

    print(f"\n✅ 汇总完成：{OUTPUT_FILE.resolve()} | 记录行数（FSFP!=0）={kept_rows}")


# =========================
# ===== 主程序 =====
# =========================

def main():
    if not MIDDLE_DIR.exists():
        raise FileNotFoundError(f"MIDDLE_DIR 不存在: {MIDDLE_DIR.resolve()}")

    PART_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in MIDDLE_DIR.iterdir() if p.suffix.lower() == ".csv"])
    if not files:
        print(f"[提示] {MIDDLE_DIR} 下没有 CSV。")
        return

    # 清空旧 part（避免混入上次结果）
    for old in PART_DIR.glob("*.csv"):
        old.unlink()

    print(f"[并发] 股票数={len(files)} | workers={MAX_WORKERS_STOCK}")
    ok = 0

    if MAX_WORKERS_STOCK and MAX_WORKERS_STOCK > 1 and len(files) > 1:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS_STOCK) as ex:
            futs = [ex.submit(_process_one_file, f) for f in files]
            for fut in as_completed(futs):
                stock_code, success, msg = fut.result()
                print(msg)
                ok += int(success)
    else:
        for f in files:
            stock_code, success, msg = _process_one_file(f)
            print(msg)
            ok += int(success)

    print(f"\n✅ Part 生成完成：成功={ok}/{len(files)} | 目录={PART_DIR.resolve()}")

    # 最后汇总，并过滤 FSFP==0
    merge_parts_to_one()


if __name__ == "__main__":
    main()
