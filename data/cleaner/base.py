import pandas as pd
import yaml as yml
# 行情表的最低必需列。后 4 个是【抓取层原始字段】，不是清洗产物 ——
#   ① 清洗要用它们：amount 算 amihud、tradestatus/isST 判停牌与涨跌停、
#      back_adj_factor 算 hfq_close，缺一个都算不出来；
#   ② health_check.py 的「合法列全集」= REQUIRED_COLUMNS | COLUMN_WHITELIST，
#      它们两边都不在就会一直被报成 extra（实测 4 条误报，2026-12-02）。
REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume",
                    "amount", "tradestatus", "isST", "back_adj_factor"]

# 财务事件表（data/storage/fundamental_event/{code}.parquet）的必需列。
# ⚠️ 只有这两个是结构性的：其余 37 列全缺也合法（某只票可能只下了 profit 一张表）。
FUNDAMENTAL_REQUIRED_COLUMNS = ["statDate", "pubDate_max"]

# 数据源 -> 必需列契约。加新数据源只往这里加一行。
# 与 COLUMN_WHITELIST 的区别：后者管「清洗环节新加的列必须登记」，
# 这里管「读进来的原始表至少得有哪些列」。
_REQUIRED_BY_KIND = {
    "stock": REQUIRED_COLUMNS,
    "fundamental": FUNDAMENTAL_REQUIRED_COLUMNS,
}

def check_not_empty(df, context=""):  # 定义了一个检查dataframe是否是空的函数，context用于存储文件名称
    if df is None or len(df) == 0:  # 如果里面啥都没有或是自身行数为0
        msg = "这个DataFrame是空的"
        if context:
            msg += f"({context})"  # 这里会追加报错文件的名称
        raise ValueError(msg)  # 这个时候会报错并输出提醒对应文件


# 此函数用于检查dataframe的数据是否都有在契约里定义的列
def check_required_columns(df, required=None, *, kind: str = "stock"):
    """检查必需列。

    required : 临时清单，传了就优先（现有 6 处位置调用靠它，语义不变）
    kind     : 走 _REQUIRED_BY_KIND 登记的那套契约，默认 "stock"
               关键字专用，避免和第二个位置参数打架

    只管「列存不存在」。值能不能用是另一回事（比如 pubDate_max 全 NULL）。
    """
    if required is not None:
        cols = required
    else:
        if kind not in _REQUIRED_BY_KIND:
            raise ValueError(
                f"未知的数据类型 kind={kind!r}，可选 {sorted(_REQUIRED_BY_KIND)}")
        cols = _REQUIRED_BY_KIND[kind]
    # missing列表自动基于内部的条件添加未出现的列
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"缺了这些必须列: {missing}")  # 此时报错并输出对应的缺失列


COLUMN_WHITELIST = {  # 在进行数据清洗时有时候会计算出新的指标要添加到原有的OHLCV数据中，为了保证数据的一致性。
    "is_suspended":            "停牌环节加：停牌=1",  # 这里先定义了一部分可以添加的指标，后续还要添加的话进行修改即可
    "hfq_close":               "复权环节加:后复权收盘价",
    "low_liquidity":           "流动性环节加：流动性差=1",
    "suspension_days":         "连续停牌日期",
    "is_resume":               "复牌日",
    "resume_after_days":       "复牌日统计停牌日期长度",
    "is_price_bad":            "价格加价格异常判定：价格不可用=1",
    "is_amt_vol_bad":          "价格环节加量额判定异常：量额异常=1",
    "ret_1d_hfq":              "今天相较前天复权后价格变动的百分比",
    "hfq_open":                "复权环节加：后复权开盘价（仅供比率用途 / T+1 开盘成交用）",
    "flag_open_limit_up":      "涨跌停环节加：开盘即涨停=1（买不到）",
    "flag_open_limit_down":    "涨跌停环节加：开盘即跌停=1（卖不掉）",
    "flag_new_listing":        "涨跌停环节加：处于新股无涨跌幅期=1",
    "turn":                    "抓取层新增：换手率（百分数，如 0.1234 表示 0.1234%）",
    "float_mv":                "派生环节加：流通市值 = close(未复权) × volume/(turn/100)",

    # ── 抓取层新增的估值四列（2026-11-23）──
    # 都是 baostock 日 K 线直接返回的【时点值】，我们不做任何计算。
    #     口径：基于【未复权价格】，绝不能和 hfq_close 混用 ——
    #     复权价是"按今天口径回推的历史价"，和当时的股本/净资产不匹配。
    #     登记在这里是为了 ops/health_check.py 的"合法列全集"
    #    （health_check.py:54 REGISTERED_COLS = REQUIRED_COLUMNS | COLUMN_WHITELIST），
    #    不是为了 pipeline.check_new_columns —— 那个只看"环节新增的列"。
    "peTTM":                   "抓取层新增：滚动市盈率（时点值，未复权价口径）",
    "pbMRQ":                   "抓取层新增：市净率 MRQ（时点值，未复权价口径）",
    "psTTM":                   "抓取层新增：滚动市销率（时点值，未复权价口径）",
    "pcfNcfTTM":               "抓取层新增：滚动市现率（时点值，未复权价口径）",

    # ── 财务数据摊平后的结构列（2026-11-27，T-6.2）──
    # 由 fundamental_fill 从事件宽表（47 行 × 39 列）摊到交易日，产出 72 列里的 43 列财务侧。
    #    逐列口径不在本表重复：32 个指标的定义见 data/fundamental_merge.py 的 CALIBER，
    #    可见性规则（五个 pubDate 各自 as-of、禁止跨期填充）见 PITFALLS #33 / #34。
    #    32 个指标列暂未登记 —— 等全库财务数据下载完成、列名稳定后再按组补上。
    #    在那之前 ops/health_check.py 会把它们报成 extra，属预期。
    "statDate":                "财务摊平：该行的报告期（= pubDate_max 对应那一期）",
    "pubDate_profit":          "财务摊平：利润表最后一次公告日（五表各自 as-of，见 #33）",
    "pubDate_growth":          "财务摊平：成长表最后一次公告日",
    "pubDate_balance":         "财务摊平：资产负债表最后一次公告日",
    "pubDate_operation":       "财务摊平：营运表最后一次公告日",
    "pubDate_cashflow":        "财务摊平：现金流量表最后一次公告日",
    "lag_profit":              "财务摊平：交易日 − pubDate_profit（天，精确值不是下界）",
    "lag_growth":              "财务摊平：交易日 − pubDate_growth",
    "lag_balance":             "财务摊平：交易日 − pubDate_balance",
    "lag_operation":           "财务摊平：交易日 − pubDate_operation",
    "lag_cashflow":            "财务摊平：交易日 − pubDate_cashflow",
    
    #————财务数据具体抓取的结果，包含了32个具体的指标————#
    #公司自身季度盈利能力：
    "roeAvg":                  "净资产收益率:归属母公司股东净利润/[(期初归属母公司股东的权益+期末归属母公司股东的权益)/2]*100%",
    "npMargin":                "销售净利率:净利润/营业收入*100%",
    "gpMargin":                "销售毛利率:毛利/营业收入100%=(营业收入-营业成本)/营业收入100%",
    "netProfit":              "净利润",
    "epsTTM":                  "每股收益",
    "MBRevenue":               "主营营业收入",
    "totalShare":              "总股本",
    "liqaShare":               "流通股本",
    #公司自身季频盈利能力:
    "YOYEquity":               "净资产同比增长率：(本期净资产 − 上年同期) / |上年同期| · 小数",
    "YOYAsset":                "总资产同比增长率：总资产增速",
    "YOYNI":                   "净利润同比增长率：净利润增速",
    "YOYEPSBasic":             "基本每股收益同比增长率：基本每股收益增速",
    "YOYPNI":                  "归属母公司股东净利润同比增长率：归属母公司股东净利润增速",
    #公司自身季频总资产负债：
    "currentRatio":            "资产流动比率：流动资产 / 流动负债",
    "quickRatio":              "资产速动比率：(流动资产−存货净额) / 流动负债",
    "cashRatio":               "现金比率：(货币资金+交易性金融资产) / 流动负债",
    "YOYLiability":            "总负债同比增长率：总负债增速",
    "liabilityToAsset":        "资产负债率：负债总额 / 资产总额（杠杆率）",
    "assetToEquity":           "权益乘数：资产总额 / 股东权益 = 1/(1−资产负债率)",
    #公司自身季频运运营能力：
    "NRTurnRatio":             "应收账款周转率：营业收入 / 平均应收 · 次",
    "NRTurnDays":              "应收账款周转天数：应收周转天数（分母 90/180/270/360）",
    "INVTurnRatio":            "存货周转率：营业成本 / 平均存货 · 次",
    "INVTurnDays":             "存货周转天数：存货周转天数",
    "CATurnRatio":             "流动资产周转率：营业总收入 / 平均流动资产 · 次",
    "AssetTurnRatio":          "总资产周转率：营业总收入 / 平均总资产 · 次",  
    #公司自身季频现金流：
    "CAToAsset":               "流动资产除以总资产：流动资产 / 总资产",
    "NCAToAsset":              "非流动资产除以总资产：非流动资产 / 总资产（与上行相加应 = 1）",
    "tangibleAssetToAsset":    "有形资产除以总资产：有形资产 / 总资产",
    "ebitToInterest":          "以获利息倍数：息税前利润 / 利息费用 · 倍",
    "CFOToOR":                 "经营活动产生的现金流量净额除以营业总收入：经营现金流净额 / 营业收入",
    "CFOToNP":                 "经营性现金净流量除以净利润：经营现金流净额 / 净利润（净利为负时符号翻转）",
    "CFOToGr":                 "经营性现金净流量除以营业总收入：经营现金流净额 / 营业总收入",
    #    仅期频中间产物：【不会】进 cleaner_daily ——
    #    fundamental_fill 按 output_columns() 从零建表，不在清单里的一律丢。
    #    登记它是为了让 pipeline.check_new_columns 不每票打一条同样的告警（5,477 条噪音）。
    #    它的记录在 fund_quality 的 attrs（fixed / fix_rate）里。
    "fund_fix_bits":           "财务体检：liabilityToAsset 单位修正位（0/1），期频中间产物"
}


def check_new_columns(before_cols, after_cols):  # 这是一个进行清洗前后表格内对已有数据进行筛查的函数
    # new列表自动基于前一个列表的数据将后一个列表的数据进行筛选，并添加未出现的列
    new = [c for c in after_cols if c not in before_cols]
    # 这里根据上一步白名单的定义进行筛选，如出现新的指标将自动返回新添加的指标
    return [c for c in new if c not in COLUMN_WHITELIST]


def read_param(params, key, default):  # 此函数用于安全读取字典内对应的参数，如果没有或为空就输出默认值
    return params.get(key, default)  # 输出读取的值


def as_int(v, default=0):  # 此函数用于将输入的字符串或数字转换为整数，如果无法转换就会输出默认值或是报错

    try:
        return int(float(v))   # 先转 float 兼容 "1.0", 再截成 int
    except (TypeError, ValueError):
        return default


def as_float(v, default=0.0):  # 此函数用于将输入的字符串或数字转换为浮点数，如果无法转换就会默认输出并报错
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def new_step_report(name):  # 这里输出一个步骤处理的数据的报告
    return {"name": name, "status": "ok", "metrics": {}, "columns_added": [],  # 这里是报告的具体形式
            "warnings": [], "errors": []}


def add_warning(report, msg):  # 这里用于处理报告中出现的警告信息
    report["warnings"].append(msg)  # 如果出现警告就会添加信息
    if report["status"] == "ok":  # 如果状态正常就会将状态改为存在警告
        report["status"] = "has_warnings"


def add_error(report, msg, exc=None):  # 这里用于处理存在的错误信息，但不会让程序崩溃
    import traceback
    if exc:
        # 这里会输出三类数据：1.报错信息 2.报错类型 3.问题发生的位置
        msg = f"{msg} | {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    report["errors"].append(msg)  # 最后会将报错信息添加到报告中
    report["status"] = "error"  # 状态更改生效为error


def finish_step_report(report, metrics):  # 此函数用于输出函数运行后的完整的报告
    report["metrics"] = metrics
    return report


# ── 清洗环节清单（唯一权威是 pipeline.PIPELINE；这份常量给"不能依赖 pipeline 的模块"用）──
# backtest/panel.py 只需要环节名来做缓存身份校验 —— 它不该为了一串名字去 import 整个管线
# （那会让 data ↔ backtest 互相依赖）。两边一致性由 pipeline.py 的断言守着。
PIPELINE_NAMES = ("align", "suspension", "price",
                  "limits", "adjust", "derived")
