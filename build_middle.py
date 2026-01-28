import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict

import pandas as pd
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed


# =============================
# Config
# =============================
@dataclass
class Config:
    # input/
    #   Af_Co.xlsx
    #   news_csv/<stock>.csv
    #   news_html/<stock>/<id>.html
    input_dir: Path = Path("input")
    news_csv_dirname: str = "news_csv"
    news_html_dirname: str = "news_html"
    afco_filename: str = "Af_Co.xlsx"

    # output/middle/<stock>.csv
    output_dir: Path = Path("output")
    middle_dirname: str = "middle"
    out_encoding_csv: str = "utf-8-sig"

    # column detection (auto); you can override if needed
    force_date_col: Optional[str] = None
    force_id_col: Optional[str] = None
    force_link_col: Optional[str] = None

    # html parse
    html_encoding: str = "utf-8"
    bs4_parser: str = "lxml"

    # keep original columns in output?
    keep_all_original_cols: bool = True

    # ===== 新增：标题必须包含公司名（可控开关）=====
    require_company_in_title: bool = False

    # ===== 新增：并发参数 =====
    # 股票级并发：同时处理多少个 stock CSV
    max_workers_stock: int = 8
    # HTML级并发：同一 stock 内同时解析多少个 HTML
    max_workers_html: int = 16




# =============================
# Keywords
# =============================
FINANCIAL_WORDS = [
    "财务", "会计", "审计", "税款", "账目", "资产", "负债", "收入", "利润", "业绩",
    "偿付", "现金流", "预算", "开支", "经营", "债务", "资金", "贷款", "费用", "融资",
    "投资", "报表", "财报", "披露"
]

FRAUD_WORDS = [
    "造假", "作假", "涉嫌", "指控", "失实", "爆出", "虚假", "弄虚作假", "捏造", "炒作",
    "不实", "隐瞒", "利益输送", "爆料", "起底", "查出", "不属实", "篡改", "黑幕", "舞弊",
    "欺诈", "疑点", "违反", "虚报", "揭露", "纠纷", "举报", "偷工减料", "虚增", "虚减"
]

FIN_PAT = re.compile("|".join(map(re.escape, FINANCIAL_WORDS)))
FRAUD_PAT = re.compile("|".join(map(re.escape, FRAUD_WORDS)))
ID_IN_LINK_RE = re.compile(r"id=(\d+)")


# =============================
# Utilities
# =============================
def clean_company_name(name: str) -> str:
    """清洗公司名：去空格、去ST/*ST前缀、去尾部A"""
    if not isinstance(name, str):
        return ""
    name = name.strip()
    name = re.sub(r"^\*?ST", "", name)  # ST / *ST
    name = re.sub(r"A$", "", name)      # 尾部 A
    return name


def load_afco_and_maps(afco_path: Path) -> Tuple[List[str], Dict[str, str]]:
    """从 Af_Co.xlsx 读取并清洗公司名列表 + stock_code -> company_name 映射。"""
    afco = pd.read_excel(afco_path, dtype={"Stkcd": str})
    if "Stkcd" not in afco.columns or "Stknmec" not in afco.columns:
        raise ValueError("Af_Co.xlsx 需要包含列：Stkcd, Stknmec")

    afco["CleanName"] = afco["Stknmec"].apply(clean_company_name)

    # 全市场公司名（去重、排序）
    names = [n for n in sorted(set(afco["CleanName"])) if isinstance(n, str) and n]

    # stock -> company_name
    stkcd_to_name = dict(zip(afco["Stkcd"].astype(str), afco["CleanName"].astype(str)))

    return names, stkcd_to_name


def detect_col(df: pd.DataFrame, exact_candidates: List[str], fuzzy_keywords: List[str]) -> Optional[str]:
    """先精确匹配列名，再用模糊关键词匹配。"""
    cols = list(df.columns)
    for c in exact_candidates:
        if c in cols:
            return c
    low = {str(c).lower(): c for c in cols}
    for k in fuzzy_keywords:
        k = k.lower()
        for lc, orig in low.items():
            if k in lc:
                return orig
    return None


def resolve_id_and_link_cols(df: pd.DataFrame, cfg: Config) -> Tuple[Optional[str], Optional[str]]:
    """
    规则：优先 id 列；没有 id 列才用链接列解析。
    返回 (id_col, link_col)
    """
    if cfg.force_id_col and cfg.force_id_col in df.columns:
        return cfg.force_id_col, None

    if "id" in df.columns:
        return "id", None

    if cfg.force_link_col and cfg.force_link_col in df.columns:
        return None, cfg.force_link_col

    link_col = detect_col(
        df,
        exact_candidates=["详情链接", "链接", "url", "URL", "link", "href"],
        fuzzy_keywords=["链接", "url", "link", "href"]
    )
    return None, link_col


def resolve_date_col(df: pd.DataFrame, cfg: Config) -> str:
    if cfg.force_date_col and cfg.force_date_col in df.columns:
        return cfg.force_date_col

    date_col = detect_col(
        df,
        exact_candidates=["日期", "发布时间", "时间", "date", "pub_date", "publish_date"],
        fuzzy_keywords=["日期", "时间", "date", "publish", "pub"]
    )
    if not date_col:
        raise ValueError("无法识别日期列（可用 Config.force_date_col 强制指定）")
    return date_col


def make_news_id(df: pd.DataFrame, id_col: Optional[str], link_col: Optional[str]) -> pd.Series:
    """
    生成 news_id：
    - 有 id_col：直接用
    - 否则：从 link_col 解析 id=xxxx
    """
    if id_col:
        s = df[id_col].astype(str).str.strip()
        s = s.str.replace(r"\.0$", "", regex=True)
        s = s.str.replace(r"\s+", "", regex=True)

        # 更稳的空值归一
        low = s.str.lower()
        s = s.where(~low.isin({"nan", "none", "null", ""}), None)
        return s

    if link_col:
        def parse_id(x):
            if pd.isna(x):
                return None
            m = ID_IN_LINK_RE.search(str(x))
            return m.group(1) if m else None

        return df[link_col].apply(parse_id)

    return pd.Series([None] * len(df))


def extract_title_paragraphs(html_path: Path, encoding: str, parser: str) -> Tuple[str, List[str]]:
    """
    解析 HTML：title=h2#title，正文=div#text.bmainbody2 下的 p。
    """
    with open(html_path, "r", encoding=encoding) as f:
        soup = BeautifulSoup(f.read(), parser)

    title_tag = soup.find("h2", id="title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    content_div = soup.find("div", id="text", class_="bmainbody2")
    paragraphs: List[str] = []
    if content_div:
        for p in content_div.find_all("p", recursive=False):
            text = "".join(p.stripped_strings)
            if text:
                paragraphs.append(text)

        if not paragraphs:
            full_text = content_div.get_text(separator="\n", strip=True)
            paragraphs = [line for line in full_text.split("\n") if line.strip()]

    return title, paragraphs


def count_words_in_text(text: str, words: List[str]) -> int:
    return sum(len(re.findall(re.escape(w), text)) for w in words)


def compute_html_features(
    html_path: Path,
    all_company_names: List[str],
    company_name: str,
    cfg: Config
) -> Tuple[int, float, int, str]:
    """
    输出:
      is_fraud: 0/1（同段财务+舞弊）
      K: float（同段命中的财务词+舞弊词总次数）
      company_count: int（全文出现的公司名数量）
      status: ok / missing_html / empty / no_match / parse_fail / company_not_in_title
    """
    if not html_path.exists():
        return 0, 0.0, 0, "missing_html"

    try:
        title, paragraphs = extract_title_paragraphs(html_path, cfg.html_encoding, cfg.bs4_parser)
    except Exception:
        return 0, 0.0, 0, "parse_fail"

    if not title and not paragraphs:
        return 0, 0.0, 0, "empty"

    # ===== 新增：标题必须包含该公司的公司名（可控）=====
    if cfg.require_company_in_title:
        if not title or not company_name:
            return 0, 0.0, 0, "company_not_in_title"
        if re.search(re.escape(company_name), title) is None:
            return 0, 0.0, 0, "company_not_in_title"

    all_texts = paragraphs.copy()
    if title:
        all_texts.insert(0, title)

    matched_paras = [p for p in all_texts if FIN_PAT.search(p) and FRAUD_PAT.search(p)]
    if not matched_paras:
        return 0, 0.0, 0, "no_match"

    # K：只统计 matched 段落
    K = 0
    for p in matched_paras:
        K += count_words_in_text(p, FINANCIAL_WORDS)
        K += count_words_in_text(p, FRAUD_WORDS)

    # company_count：全文出现公司名数量
    full_text = "".join(all_texts)
    company_count = 0
    for name in all_company_names:
        if name and re.search(re.escape(name), full_text):
            company_count += 1

    return 1, float(K), int(company_count), "ok"


# =============================
# Per-stock processing
# =============================
def build_middle_for_one_stock(
    csv_path: Path,
    stock_code: str,
    company_name: str,
    all_company_names: List[str],
    cfg: Config
) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype={"id": str}, encoding_errors="ignore")

    date_col = resolve_date_col(df, cfg)
    id_col, link_col = resolve_id_and_link_cols(df, cfg)

    if id_col is None and link_col is None:
        raise ValueError(f"{csv_path.name}: 既没有 id 列，也无法识别链接列（无法对齐HTML）")

    # 标准化 date
    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["date"]).copy()

    # 生成 news_id
    df["news_id"] = make_news_id(df, id_col=id_col, link_col=link_col)
    df = df.dropna(subset=["news_id"]).copy()
    df["news_id"] = df["news_id"].astype(str).str.strip()
    df = df[df["news_id"].ne("")].copy()

    df["stock_code"] = stock_code

    html_dir = cfg.input_dir / cfg.news_html_dirname / stock_code

    # ===== HTML 并发计算 =====
    def _one(nid: str):
        html_path = html_dir / f"{nid}.html"
        return nid, compute_html_features(html_path, all_company_names, company_name, cfg)

    results = {}
    nids = df["news_id"].tolist()
    if cfg.max_workers_html and cfg.max_workers_html > 1 and len(nids) > 1:
        with ThreadPoolExecutor(max_workers=cfg.max_workers_html) as ex:
            futs = [ex.submit(_one, nid) for nid in nids]
            for fut in as_completed(futs):
                nid, (is_fraud, K, company_count, status) = fut.result()
                results[nid] = (is_fraud, K, company_count, status)
    else:
        for nid in nids:
            nid, (is_fraud, K, company_count, status) = _one(nid)
            results[nid] = (is_fraud, K, company_count, status)

    # 按 df 顺序回填
    is_fraud_list, K_list, company_count_list, status_list = [], [], [], []
    for nid in df["news_id"].tolist():
        is_fraud, K, company_count, status = results.get(nid, (0, 0.0, 0, "parse_fail"))
        is_fraud_list.append(is_fraud)
        K_list.append(K)
        company_count_list.append(company_count)
        status_list.append(status)

    df["is_fraud"] = is_fraud_list
    df["K"] = K_list
    df["company_count"] = company_count_list
    df["parse_status"] = status_list

    df = df.sort_values("date").reset_index(drop=True)

    if not cfg.keep_all_original_cols:
        df = df[["stock_code", "news_id", "date", "is_fraud", "K", "company_count", "parse_status"]]

    return df


# =============================
# Main
# =============================
def main():
    cfg = Config()

    afco_path = cfg.input_dir / cfg.afco_filename
    news_csv_root = cfg.input_dir / cfg.news_csv_dirname
    out_root = cfg.output_dir / cfg.middle_dirname
    out_root.mkdir(parents=True, exist_ok=True)

    if not afco_path.exists():
        raise FileNotFoundError(f"缺少公司主表：{afco_path}")
    if not news_csv_root.exists():
        raise FileNotFoundError(f"缺少新闻CSV文件夹：{news_csv_root}")

    all_company_names, stkcd_to_name = load_afco_and_maps(afco_path)
    print(f"[公司主表] 清洗后公司名数量：{len(all_company_names)}")

    csv_files = sorted([p for p in news_csv_root.iterdir() if p.suffix.lower() == ".csv"])
    if not csv_files:
        print(f"[提示] {news_csv_root} 下没有 CSV。")
        return

    # ===== 股票级并发 =====
    def _process_one_stock(csv_path: Path):
        stock_code = csv_path.stem
        company_name = stkcd_to_name.get(str(stock_code), "")
        try:
            middle_df = build_middle_for_one_stock(
                csv_path=csv_path,
                stock_code=stock_code,
                company_name=company_name,
                all_company_names=all_company_names,
                cfg=cfg
            )
        except Exception as e:
            return stock_code, False, f"[跳过] {csv_path.name}: 处理失败 -> {e}"

        out_path = out_root / f"{stock_code}.csv"
        middle_df.to_csv(out_path, index=False, encoding=cfg.out_encoding_csv)

        total_rows = len(middle_df)
        ok_rows = int((middle_df["parse_status"] == "ok").sum())
        fraud_rows = int(middle_df["is_fraud"].sum())
        missing_html = int((middle_df["parse_status"] == "missing_html").sum())
        parse_fail = int((middle_df["parse_status"] == "parse_fail").sum())
        not_in_title = int((middle_df["parse_status"] == "company_not_in_title").sum())

        msg = (
            f"[完成] {stock_code}: rows={total_rows}, fraud={fraud_rows}, ok_html={ok_rows}, "
            f"missing_html={missing_html}, parse_fail={parse_fail}, company_not_in_title={not_in_title} -> {out_path}"
        )
        return stock_code, True, msg

    if cfg.max_workers_stock and cfg.max_workers_stock > 1 and len(csv_files) > 1:
        with ThreadPoolExecutor(max_workers=cfg.max_workers_stock) as ex:
            futs = [ex.submit(_process_one_stock, p) for p in csv_files]
            for fut in as_completed(futs):
                _, _, msg = fut.result()
                print(msg)
    else:
        for p in csv_files:
            _, _, msg = _process_one_stock(p)
            print(msg)

    print(f"\n✅ 已生成中间表：{(cfg.output_dir / cfg.middle_dirname).resolve()}")


if __name__ == "__main__":
    main()
