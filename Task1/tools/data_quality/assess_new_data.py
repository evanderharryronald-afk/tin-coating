"""
assess_new_data.py —— 新批次主表独立评估（覆盖度 + 输入漂移 + 预测侧监控）
==========================================================================

前置：实验室分析中心 CSV 未到齐，只有现场 ETL1 主表（ProdcoilDataSReport）
运行：
    python tools/data_quality/assess_new_data.py
    python tools/data_quality/assess_new_data.py --config tools/data_quality/assess_config.yaml

输出目录结构（自动创建）：
    {output_dir}/
      coverage/  coverage_summary.csv + coverage_summary.xlsx + coverage_by_group.png
      drift/     psi_heatmap.png + psi_by_feature.csv + psi_by_group_month.csv
      prediction/ pred_delta_distribution.png + pred_delta_summary.csv
      report.md   业务方可读的 Markdown 结论摘要

说明：
  - 脚本内部做"轻量清洗"：把主表原始列名（merge.py schema 解析后的语义名）
    映射到模型期望的特征列名（Steel_Grade_Encoded / Top_Current_Sum / ...），
    跳过副表 merge 环节，避免丢失"没有实验室值的主表行"。
  - 所有结论都**不把预测 Δ 当真值**，只看分布形态是否落在训练期历史范围。
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

warnings.filterwarnings("ignore")


# ── matplotlib 中文字体兜底 ───────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    plt = None

import seaborn as sns  # noqa: F401  # 热图用


# ══════════════════════════════════════════════════════════════════════════════
#  工具函数
# ══════════════════════════════════════════════════════════════════════════════

def log(msg: str) -> None:
    print(msg, flush=True)


def die(msg: str) -> None:
    print(f"❌ ERROR: {msg}", flush=True)
    sys.exit(1)


def pct(x: float, total: float) -> str:
    return f"{x / total * 100:.1f}%" if total else "—"


# ══════════════════════════════════════════════════════════════════════════════
#  0. 规格分组（复用 drift.py / grouping.py 同款逻辑）
# ══════════════════════════════════════════════════════════════════════════════

def build_setpoint_group(df: pd.DataFrame, top_col: str, bot_col: str) -> pd.DataFrame:
    """返回带 Setpoint_Group_Label 的 DataFrame；top/bot 列名容错自动匹配。"""
    df = df.copy()
    # 容错：主表原始列名可能和 config 里不一样（merge.py 的 schema 会重命名）
    top_c = _match_col(df, top_col)
    bot_c = _match_col(df, bot_col)
    if top_c is None or bot_c is None:
        log(f"⚠️ 找不到规格分组列：Top={top_c}, Bot={bot_c}。跳过分组。")
        df["Setpoint_Group_Label"] = "UNKNOWN"
        return df
    df["Setpoint_Group_Label"] = df.apply(
        lambda r: f"Top{r[top_c]}_Bot{r[bot_c]}", axis=1
    )
    return df


def _match_col(df: pd.DataFrame, wanted: str) -> str | None:
    """列名宽松匹配：精确匹配 → 包含匹配（大小写不敏感）→ None。"""
    if wanted in df.columns:
        return wanted
    low = wanted.lower()
    for c in df.columns:
        if low in str(c).lower():
            return c
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  1. PSI（Population Stability Index）
# ══════════════════════════════════════════════════════════════════════════════

def psi(actual: np.ndarray, expected: np.ndarray, bins: int = 10) -> float:
    """两分布 PSI。按 expected 分箱（十分位或 bins 个等宽箱），actual 映射到同一组。"""
    a = np.asarray(actual, dtype=float)
    e = np.asarray(expected, dtype=float)
    a = a[~np.isnan(a)]
    e = e[~np.isnan(e)]
    if len(a) < 10 or len(e) < 10:
        return np.nan
    try:
        breakpoints = np.quantile(e, np.linspace(0, 1, bins + 1))
        breakpoints = np.unique(breakpoints)
        if len(breakpoints) < 3:
            # 全相同值
            return 0.0
        p_exp, _ = np.histogram(e, bins=breakpoints)
        p_act, _ = np.histogram(a, bins=breakpoints)
        p_exp = p_exp / p_exp.sum()
        p_act = p_act / p_act.sum()
    except Exception:
        return np.nan

    p_exp = np.clip(p_exp, 1e-6, None)
    p_act = np.clip(p_act, 1e-6, None)
    return float(np.sum((p_act - p_exp) * np.log(p_act / p_exp)))


def psi_verdict(v: float, stable: float = 0.1, warn: float = 0.25) -> str:
    if np.isnan(v):
        return "样本不足"
    if v < stable:
        return "稳定"
    if v < warn:
        return "可疑漂移"
    return "严重漂移"


# ══════════════════════════════════════════════════════════════════════════════
#  2. 轻量清洗 + 模型特征映射
# ══════════════════════════════════════════════════════════════════════════════

# 主表原始列名（merge.py schema 解析 + rename_patch）→ 模型期望列名
# 模型期望列名见 tin_coating.eda.grouping._get_feature_cols
# 注：这里只做"原始主表 → 模型列名"的必要映射，不做副表 merge。
RAW_2_MODEL_MAP = {
    # Speed
    "Speed[m/min]_Process_Avg": "Speed[m/min]_Process_Avg",
    # 几何
    "Dimension_[mm]_Thickness": "Dimension_[mm]_Thickness",
    "Dimension_[mm]_Width": "Dimension_[mm]_Width",
    "Dimension_[mm]_Length": "Dimension_[mm]_Length",
    # 在线实际值（Top/Bot 表面 Avg）
    "Tin Weight_Actual[g/m2]_GALV_WEIGHT_TOP_Avg": "Tin Weight_Actual[g/m2]_GALV_WEIGHT_TOP_Avg",
    "Tin Weight_Actual[g/m2]_GALV_WEIGHT_BOT_Avg": "Tin Weight_Actual[g/m2]_GALV_WEIGHT_BOT_Avg",
}


def _steel_grade_encode(s: str, vocab: list[str]) -> int:
    """steel grade → 整数编码；vocab 从训练集建，主表里出现新 grade 则为 -1。"""
    try:
        return vocab.index(str(s).strip())
    except (ValueError, AttributeError):
        return -1


def _build_current_sum(df: pd.DataFrame, prefix: str = "Top") -> pd.Series:
    """36 段电流求和 → Top_Current_Sum / Bot_Current_Sum。
    主表里 36 段电流列名：Tining Section_CURRENT[A]_GL_1_Avg ... GL_36_Avg
    """
    gl_cols = []
    for i in range(1, 37):
        # 匹配 "GL_N_Avg" 后缀，兼容不同 rename_patch 变体
        pat = f"GL_{i}_Avg"
        cand = next((c for c in df.columns if pat in str(c)), None)
        if cand:
            gl_cols.append(cand)
    if not gl_cols:
        return pd.Series(np.nan, index=df.index, name=f"{prefix}_Current_Sum")
    return df[gl_cols].sum(axis=1, skipna=True).rename(f"{prefix}_Current_Sum")


def _build_current_per_speed(df: pd.DataFrame, prefix: str) -> pd.Series:
    col_sum = f"{prefix}_Current_Sum"
    if col_sum not in df.columns:
        df = df.assign(**{col_sum: _build_current_sum(df, prefix)})
    speed_col = _match_col(df, "Speed[m/min]_Process_Avg")
    if speed_col is None:
        return pd.Series(np.nan, index=df.index, name=f"{prefix}_Current_Per_Speed")
    denom = df[speed_col].replace(0, np.nan)
    return (df[col_sum] / denom).rename(f"{prefix}_Current_Per_Speed")


def _build_theoretical_factor(df: pd.DataFrame, prefix: str) -> pd.Series:
    """模型里这个是一个经验系数，主表没有，暂时用 1.0 填充。
    如果你有更合理的估计，改这里。
    """
    return pd.Series(1.0, index=df.index, name=f"{prefix}_Theoretical_Factor")


def _ensure_true_delta(df: pd.DataFrame, top_col: str, bot_col: str) -> pd.DataFrame:
    """基线里 Top_Delta / Bot_Delta 通常不存在（clean.py 里现场算）。
    公式：实验室镀层重量A(XA1_0) - 在线实际值 GALV_WEIGHT_{TOP/BOT}_Avg。
    """
    df = df.copy()
    for delta_col, lab_col, online_col in [
        ("Top_Delta", "上表面镀层重量A(XA1_0)", "Tin Weight_Actual[g/m2]_GALV_WEIGHT_TOP_Avg"),
        ("Bot_Delta", "下表面镀层重量A(XA1_0)", "Tin Weight_Actual[g/m2]_GALV_WEIGHT_BOT_Avg"),
    ]:
        if delta_col in df.columns:
            continue
        lc = _match_col(df, lab_col)
        oc = _match_col(df, online_col)
        if lc and oc:
            df[delta_col] = df[lc] - df[oc]
            log(f"  现场算 {delta_col} = {lc} - {oc}")
        else:
            log(f"  ⚠️ 算不出 {delta_col}，缺列：lab={lc}, online={oc}")
    return df


def light_clean(new_df: pd.DataFrame, baseline_steel_vocab: list[str]) -> pd.DataFrame:
    """原始主表 → 模型期望特征列。跳过副表 merge，保留所有新批次行。"""
    df = new_df.copy()

    # 1. 直接列名映射
    for raw_col, model_col in RAW_2_MODEL_MAP.items():
        src = _match_col(df, raw_col)
        if src is not None and src != model_col:
            df[model_col] = df[src]

    # 2. Steel Grade → encoded
    steel_src = _match_col(df, "Steel Grade") or _match_col(df, "SteelGrade")
    if steel_src is not None:
        df["Steel_Grade_Encoded"] = df[steel_src].apply(lambda x: _steel_grade_encode(x, baseline_steel_vocab))
    else:
        df["Steel_Grade_Encoded"] = -1

    # 3. 36 段电流派生特征
    for prefix in ("Top", "Bot"):
        df[f"{prefix}_Current_Sum"] = _build_current_sum(df, prefix)
        df[f"{prefix}_Current_Per_Speed"] = _build_current_per_speed(df, prefix)
        df[f"{prefix}_Theoretical_Factor"] = _build_theoretical_factor(df, prefix)

    # 4. 必要列缺失兜底（避免模型 loader 报 KeyError）
    required_any = [
        "Speed[m/min]_Process_Avg",
        "Dimension_[mm]_Thickness",
        "Dimension_[mm]_Width",
        "Dimension_[mm]_Length",
        "Steel_Grade_Encoded",
    ]
    for col in required_any:
        if col not in df.columns:
            df[col] = np.nan

    return df


# ══════════════════════════════════════════════════════════════════════════════
#  3. 覆盖度评估
# ══════════════════════════════════════════════════════════════════════════════

def assess_coverage(new_df: pd.DataFrame, baseline_df: pd.DataFrame, cfg: dict, out_dir: Path) -> dict:
    log("\n" + "=" * 60)
    log("[1/3] 覆盖度评估")
    log("=" * 60)
    stable_min = cfg.get("stable_min", 200)
    usable_min = cfg.get("usable_min", 100)
    target_groups = cfg.get("target_groups", [])

    top_col = cfg["top_setpoint_col"]
    bot_col = cfg["bot_setpoint_col"]

    new_df_g = build_setpoint_group(new_df, top_col, bot_col)
    base_df_g = build_setpoint_group(baseline_df, top_col, bot_col)

    new_sizes = new_df_g["Setpoint_Group_Label"].value_counts()
    base_sizes = base_df_g["Setpoint_Group_Label"].value_counts()
    new_total = new_sizes.sum()
    log(f"  新批次总行数: {new_total}")
    log(f"  新批次规格组数: {len(new_sizes)}")

    if target_groups:
        known_groups = set(target_groups)
    else:
        known_groups = set(base_sizes.index)
    new_only = set(new_sizes.index) - known_groups
    missing_in_new = known_groups - set(new_sizes.index)
    overlap = known_groups & set(new_sizes.index)

    stable_mask = new_sizes >= stable_min
    usable_mask = new_sizes >= usable_min
    stable_total = new_sizes[stable_mask].sum()
    usable_total = new_sizes[usable_mask].sum()

    log(f"\n  样本 ≥ {stable_min} 的规格组: {stable_mask.sum()} 个, 覆盖 {pct(stable_total, new_total)} ({stable_total} 行)")
    log(f"  样本 ≥ {usable_min} 的规格组: {usable_mask.sum()} 个, 覆盖 {pct(usable_total, new_total)} ({usable_total} 行)")
    log(f"  训练期已有组中本批次覆盖: {len(overlap)}/{len(known_groups)} → {pct(len(overlap), len(known_groups))}")
    log(f"  新出现的规格组（训练期没有）: {len(new_only)} 个")
    if new_only:
        for g in sorted(new_only):
            log(f"    - {g}: {new_sizes[g]} 行")

    # ── 汇总表 ──
    rows = []
    for g in sorted(set(list(new_sizes.index)) | known_groups):
        n_new = int(new_sizes.get(g, 0))
        n_base = int(base_sizes.get(g, 0))
        in_train = g in known_groups
        if in_train:
            verdict = "稳定可用" if n_new >= stable_min else (
                "勉强可用" if n_new >= usable_min else "样本太少"
            )
        else:
            verdict = "新出现（训练期无）"
        rows.append({
            "规格组": g,
            "新批次行数": n_new,
            "训练期行数": n_base,
            "训练期有": in_train,
            "判断": verdict,
        })
    summary = pd.DataFrame(rows).sort_values(["训练期有", "新批次行数"], ascending=[False, False])

    cov_dir = out_dir / "coverage"
    cov_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cov_dir / "coverage_summary.csv"
    summary.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log(f"\n  [✓] 汇总表: {csv_path}")

    # ── 业务可读结论 ──
    conclusions = []
    conclusions.append(f"本批次 {new_total} 条数据，{len(new_sizes)} 个规格组。")
    conclusions.append(f"样本 ≥ {stable_min} 的 {stable_mask.sum()} 个规格组覆盖 {pct(stable_total, new_total)} 的卷，≥ {usable_min} 的 {usable_mask.sum()} 个覆盖 {pct(usable_total, new_total)}。")
    conclusions.append(f"训练期已有组在新批次里命中 {len(overlap)}/{len(known_groups)}。")
    if new_only:
        conclusions.append(f"新增规格组 {len(new_only)} 个（训练期没有）：" + "、".join(sorted(new_only)))
    return {
        "coverage_summary": summary,
        "conclusions": conclusions,
        "stats": {
            "total": int(new_total),
            "n_groups": int(len(new_sizes)),
            "stable_total": int(stable_total),
            "usable_total": int(usable_total),
            "n_stable_groups": int(stable_mask.sum()),
            "n_usable_groups": int(usable_mask.sum()),
            "n_overlap": int(len(overlap)),
            "n_new_only": int(len(new_only)),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
#  4. 输入漂移检测（PSI × 特征 × 规格组）
# ══════════════════════════════════════════════════════════════════════════════

def assess_input_drift(new_df: pd.DataFrame, baseline_df: pd.DataFrame, cfg: dict,
                       out_dir: Path) -> dict:
    log("\n" + "=" * 60)
    log("[2/3] 输入漂移检测")
    log("=" * 60)

    feature_cols_wanted = cfg.get("feature_cols", [])
    psi_stable = cfg.get("psi_stable", 0.1)
    psi_warn = cfg.get("psi_warn", 0.25)
    min_group_samples = cfg.get("min_samples_per_group", 50)

    top_col = cfg["top_setpoint_col"]
    bot_col = cfg["bot_setpoint_col"]
    time_col = cfg.get("time_col", "Produce Time")

    new_df_g = build_setpoint_group(new_df, top_col, bot_col)
    base_df_g = build_setpoint_group(baseline_df, top_col, bot_col)

    time_col_new = _match_col(new_df_g, time_col)
    time_col_base = _match_col(base_df_g, time_col)

    # ── 特征列匹配（容错） ──
    matched_features = {}
    for f in feature_cols_wanted:
        hit = _match_col(new_df_g, f)
        if hit is not None and hit in base_df_g.columns:
            matched_features[f] = hit
    log(f"  配置了 {len(feature_cols_wanted)} 个特征，两表同时命中 {len(matched_features)} 个。")
    if not matched_features:
        log("⚠️ 没有命中任何特征列，跳过漂移检测。")
        return {"psi_matrix": None, "conclusions": ["漂移检测：无特征匹配，跳过。"]}

    # ── PSI × (特征 × 整体) ──
    overall = []
    for feat_wanted, feat_hit in matched_features.items():
        a = new_df_g[feat_hit].dropna().values
        e = base_df_g[feat_hit].dropna().values
        v = psi(a, e)
        overall.append({
            "特征": feat_wanted,
            "PSI": v,
            "判断": psi_verdict(v, psi_stable, psi_warn),
            "新数据样本数": len(a),
            "基线样本数": len(e),
        })
    overall_df = pd.DataFrame(overall).sort_values("PSI", ascending=False, na_position="last")

    # ── PSI × (特征 × 规格组) 热图 ──
    new_sizes = new_df_g["Setpoint_Group_Label"].value_counts()
    groups = new_sizes[new_sizes >= min_group_samples].index.tolist()
    log(f"  参与分组 PSI 的规格组（样本 ≥ {min_group_samples}）: {len(groups)} 个")

    psi_matrix_rows = []
    for feat_wanted, feat_hit in matched_features.items():
        for g in groups:
            a = new_df_g.loc[new_df_g["Setpoint_Group_Label"] == g, feat_hit].dropna().values
            e = base_df_g.loc[base_df_g["Setpoint_Group_Label"] == g, feat_hit].dropna().values
            v = psi(a, e)
            psi_matrix_rows.append({"特征": feat_wanted, "规格组": g, "PSI": v,
                                    "判断": psi_verdict(v, psi_stable, psi_warn)})
    matrix_df = pd.DataFrame(psi_matrix_rows)

    drift_dir = out_dir / "drift"
    drift_dir.mkdir(parents=True, exist_ok=True)
    overall_df.to_csv(drift_dir / "psi_by_feature_overall.csv", index=False, encoding="utf-8-sig")
    if not matrix_df.empty:
        matrix_df.to_csv(drift_dir / "psi_heatmap_long.csv", index=False, encoding="utf-8-sig")

    # ── 画热图 ──
    heatmap_png = None
    if plt is not None and not matrix_df.empty:
        try:
            pivot = matrix_df.pivot_table(index="特征", columns="规格组", values="PSI")
            fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.2),
                                            max(6, len(pivot.index) * 0.5)))
            sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn_r", center=0.15,
                        vmin=0, vmax=0.5, ax=ax, linewidths=0.5)
            ax.set_title("PSI 热图：特征 × 规格组（绿=稳定，红=漂移）")
            fig.tight_layout()
            heatmap_png = drift_dir / "psi_heatmap.png"
            fig.savefig(heatmap_png, dpi=180)
            plt.close(fig)
            log(f"  [✓] 热图: {heatmap_png}")
        except Exception as e:
            log(f"  ⚠️ 热图渲染失败（不影响 CSV）：{e}")

    # ── 业务可读结论 ──
    conclusions = []
    n_stable = int((overall_df["判断"] == "稳定").sum())
    n_warn = int((overall_df["判断"] == "可疑漂移").sum())
    n_drift = int((overall_df["判断"] == "严重漂移").sum())
    conclusions.append(f"参与 PSI 检测的特征 {len(matched_features)} 个：稳定 {n_stable}，可疑漂移 {n_warn}，严重漂移 {n_drift}。")
    if n_drift:
        top_drift = overall_df[overall_df["判断"] == "严重漂移"].head(5)
        conclusions.append("严重漂移特征 Top 5：" + "、".join(top_drift["特征"].tolist()))
    if n_warn:
        top_warn = overall_df[overall_df["判断"] == "可疑漂移"].head(5)
        conclusions.append("可疑漂移特征 Top 5：" + "、".join(top_warn["特征"].tolist()))

    # 分组层面：最不稳定的组
    if not matrix_df.empty:
        group_psi_mean = matrix_df.groupby("规格组")["PSI"].mean().sort_values(ascending=False)
        worst_groups = group_psi_mean.head(3)
        conclusions.append("平均 PSI 最高的规格组 Top 3：" + "、".join(
            f"{g}({v:.3f})" for g, v in worst_groups.items()
        ))

    return {
        "overall_df": overall_df,
        "matrix_df": matrix_df,
        "conclusions": conclusions,
        "heatmap_path": str(heatmap_png) if heatmap_png else None,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  5. 预测侧监控（用分组模型推理，对比预测 Δ 分布）
# ══════════════════════════════════════════════════════════════════════════════

def assess_prediction(new_df: pd.DataFrame, baseline_df: pd.DataFrame, cfg: dict,
                      out_dir: Path) -> dict:
    log("\n" + "=" * 60)
    log("[3/3] 预测侧监控")
    log("=" * 60)

    top_col = cfg["top_setpoint_col"]
    bot_col = cfg["bot_setpoint_col"]
    pred_delta_top = cfg.get("pred_delta_top_col", "Top_Predicted_Delta")
    pred_delta_bot = cfg.get("pred_delta_bot_col", "Bot_Predicted_Delta")
    true_delta_top = cfg.get("true_delta_top_col", "Top_Delta")
    true_delta_bot = cfg.get("true_delta_bot_col", "Bot_Delta")
    psi_stable = cfg.get("psi_stable", 0.1)
    psi_warn = cfg.get("psi_warn", 0.25)

    # ── 1. 从基线里抽 Steel Grade vocab ──
    steel_src = _match_col(baseline_df, "Steel Grade") or _match_col(baseline_df, "SteelGrade")
    steel_vocab = []
    if steel_src is not None:
        steel_vocab = [str(x).strip() for x in baseline_df[steel_src].dropna().unique().tolist()]
    log(f"  Steel Grade vocab 大小: {len(steel_vocab)}")

    # ── 基线里可能没 Δ 列，现场算一下（clean.py 同款公式） ──
    baseline_df = _ensure_true_delta(baseline_df, top_col, bot_col)

    # ── 2. 轻量清洗新数据 ──
    try:
        new_clean = light_clean(new_df, steel_vocab)
        log(f"  [✓] 轻量清洗完成: {len(new_clean)} 行 × {len(new_clean.columns)} 列")
    except Exception as e:
        log(f"  ❌ 轻量清洗失败: {e}")
        return {"conclusions": [f"轻量清洗失败: {e}"], "summary": None}

    # ── 3. 推理 ──
    try:
        from tin_coating.inference.pipeline import PredictionPipeline
    except ImportError as e:
        log(f"  ❌ 无法导入 PredictionPipeline: {e}")
        return {"conclusions": [f"模型推理依赖不可用: {e}"], "summary": None}

    model_dir = Path(cfg.get("model_dir", "result/trained_models"))
    pipeline = PredictionPipeline(base_model_dir=str(model_dir))

    # 把规格组标签传给批量推理（pipeline 会自动按组分发模型）
    new_clean = build_setpoint_group(new_clean, top_col, bot_col)

    try:
        # 注意：inference.pipeline.PredictionPipeline.predict_batch 内部有一个既有 bug ——
        # 按组循环时用 result.loc[group_indices] = group_result 赋值，
        # 这只能更新 result 已有的列，带不出 group_result 里新增的 Top_Predicted_Delta 等预测列。
        # 这里绕过它，自己逐组调 predict_both_surfaces，把预测列按真实 index 收集进一个 pred_extra，
        # 最后 join 到 pred_df。
        pred_df = new_clean.copy()
        groups = list(new_clean["Setpoint_Group_Label"].unique())
        extra_rows = []   # list of dicts aligned to pred_df.index
        for g in groups:
            mask = pred_df["Setpoint_Group_Label"] == g
            idx = pred_df.index[mask]
            if len(idx) == 0:
                continue
            try:
                gr = pipeline.predict_both_surfaces(pred_df.loc[idx], group_label=g)
                for i in idx:
                    row = {"__index__": i}
                    for col in ("Top_Predicted_Weight", "Top_Predicted_Delta",
                                "Bot_Predicted_Weight", "Bot_Predicted_Delta"):
                        row[col] = gr.at[i, col] if col in gr.columns else np.nan
                    extra_rows.append(row)
            except Exception as e:
                log(f"  ⚠️ 规格组 {g} 推理失败（跳过）: {e}")

        if extra_rows:
            extra_df = pd.DataFrame(extra_rows).set_index("__index__")
            pred_df = pred_df.join(extra_df)

        n_top = pred_df["Top_Predicted_Delta"].notna().sum() if "Top_Predicted_Delta" in pred_df.columns else 0
        n_bot = pred_df["Bot_Predicted_Delta"].notna().sum() if "Bot_Predicted_Delta" in pred_df.columns else 0
        log(f"  [✓] 推理完成: Top {n_top} 行、Bot {n_bot} 行（{len(groups)} 个规格组遍历）")
    except Exception as e:
        log(f"  ❌ 推理失败: {e}")
        import traceback; traceback.print_exc()
        return {"conclusions": [f"推理失败: {e}"], "summary": None}

    # ── 4. 基线里的真值 Δ（基线是 merged 完整结果，有实验室值） ──
    base_delta_top = _match_col(baseline_df, true_delta_top)
    base_delta_bot = _match_col(baseline_df, true_delta_bot)
    if base_delta_top is None or base_delta_bot is None:
        log("  ⚠️ 基线里找不到真值 Δ 列，跳过分布对比。")
        return {"conclusions": ["基线缺少真值 Δ（Top_Delta/Bot_Delta），跳过预测侧对比。"],
                "summary": None}

    # ── 5. 分布对比 ──
    summary_rows = []
    for surface, pred_col, true_col in [("Top", pred_delta_top, base_delta_top),
                                        ("Bot", pred_delta_bot, base_delta_bot)]:
        pred_vals = pred_df[pred_col].dropna().values if pred_col in pred_df.columns else np.array([])
        true_vals = baseline_df[true_col].dropna().values
        if len(pred_vals) < 10 or len(true_vals) < 10:
            log(f"  ⚠️ {surface}: 样本不足（预测 {len(pred_vals)}, 真值 {len(true_vals)}），跳过对比。")
            continue
        psiv = psi(pred_vals, true_vals)
        ks_stat, ks_p = stats.ks_2samp(pred_vals, true_vals)

        summary_rows.append({
            "表面": surface,
            "预测样本数": int(len(pred_vals)),
            "真值样本数": int(len(true_vals)),
            "预测均值": float(np.mean(pred_vals)),
            "真值均值": float(np.mean(true_vals)),
            "均值差(预测-真值)": float(np.mean(pred_vals) - np.mean(true_vals)),
            "预测 std": float(np.std(pred_vals)),
            "真值 std": float(np.std(true_vals)),
            "PSI": psiv,
            "PSI 判断": psi_verdict(psiv, psi_stable, psi_warn),
            "KS 统计量": float(ks_stat),
            "KS p 值": float(ks_p),
        })

    # ── 6. 按规格组分桶的分布对比 ──
    base_df_g = build_setpoint_group(baseline_df, top_col, bot_col)
    by_group_rows = []
    groups_seen = pred_df["Setpoint_Group_Label"].value_counts()
    for g, n_new in groups_seen.items():
        g_pred = pred_df[pred_df["Setpoint_Group_Label"] == g]
        g_true = base_df_g[base_df_g["Setpoint_Group_Label"] == g]
        for surface, pred_col, true_col in [("Top", pred_delta_top, base_delta_top),
                                            ("Bot", pred_delta_bot, base_delta_bot)]:
            a = g_pred[pred_col].dropna().values if pred_col in g_pred.columns else np.array([])
            b = g_true[true_col].dropna().values
            if len(a) < 20 or len(b) < 20:
                continue
            v = psi(a, b)
            by_group_rows.append({
                "规格组": g, "表面": surface, "新样本": int(len(a)),
                "训练样本": int(len(b)), "PSI": v,
                "判断": psi_verdict(v, psi_stable, psi_warn),
            })

    pred_dir = out_dir / "prediction"
    pred_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(summary_rows)
    by_group_df = pd.DataFrame(by_group_rows)
    if not summary_df.empty:
        summary_df.to_csv(pred_dir / "pred_delta_summary.csv", index=False, encoding="utf-8-sig")
    if not by_group_df.empty:
        by_group_df.to_csv(pred_dir / "pred_delta_by_group.csv", index=False, encoding="utf-8-sig")

    # ── 分布对比图 ──
    png_path = None
    if plt is not None and not summary_df.empty:
        try:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for ax, (surface, pred_col, true_col) in zip(
                    axes,
                    [("Top", pred_delta_top, base_delta_top),
                     ("Bot", pred_delta_bot, base_delta_bot)]):
                pv = pred_df[pred_col].dropna() if pred_col in pred_df.columns else pd.Series(dtype=float)
                tv = baseline_df[true_col].dropna()
                ax.hist(pv, bins=40, alpha=0.6, density=True, label=f"新批次预测 Δ_{surface}", color="C0")
                ax.hist(tv, bins=40, alpha=0.6, density=True, label=f"训练期真值 Δ_{surface}", color="C1")
                ax.legend(fontsize=8)
                ax.set_title(f"{surface}: 预测 Δ vs 训练期真值 Δ 分布")
            fig.tight_layout()
            png_path = pred_dir / "pred_delta_distribution.png"
            fig.savefig(png_path, dpi=180)
            plt.close(fig)
            log(f"  [✓] 分布图: {png_path}")
        except Exception as e:
            log(f"  ⚠️ 分布图渲染失败：{e}")

    # ── 业务可读结论 ──
    conclusions = []
    if not summary_df.empty:
        for _, row in summary_df.iterrows():
            conclusions.append(
                f"{row['表面']} 表面：预测 PSI={row['PSI']:.3f}（{row['PSI 判断']}），"
                f"均值差(预测-真值)={row['均值差(预测-真值)']:.3f} g/m²。"
            )
        n_drift = int((summary_df["PSI 判断"] == "严重漂移").sum())
        n_warn = int((summary_df["PSI 判断"] == "可疑漂移").sum())
        n_stable = int((summary_df["PSI 判断"] == "稳定").sum())
        conclusions.append(f"总体：稳定 {n_stable}，可疑漂移 {n_warn}，严重漂移 {n_drift}。")
    if not by_group_df.empty:
        worst = by_group_df.sort_values("PSI", ascending=False).head(3)
        conclusions.append("PSI 最高的 (规格组, 表面) Top 3：" + "、".join(
            f"({r['规格组']},{r['表面']},{r['PSI']:.3f})" for _, r in worst.iterrows()
        ))

    return {
        "summary_df": summary_df,
        "by_group_df": by_group_df,
        "conclusions": conclusions,
        "png_path": str(png_path) if png_path else None,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  6. 汇总 Markdown 报告
# ══════════════════════════════════════════════════════════════════════════════

def write_markdown_report(coverage: dict, drift: dict, prediction: dict,
                          cfg_path: Path, out_dir: Path) -> Path:
    lines = []
    lines.append(f"# 新批次主表独立评估报告")
    lines.append(f"")
    lines.append(f"- **配置文件**: `{cfg_path}`")
    lines.append(f"- **生成时间**: {datetime.now():%Y-%m-%d %H:%M:%S}")
    lines.append(f"- **输出目录**: `{out_dir}`")
    lines.append("")

    # ── 1. 覆盖度 ──
    lines.append("## 1. 覆盖度评估")
    for c in coverage.get("conclusions", []):
        lines.append(f"- {c}")
    stats = coverage.get("stats", {})
    if stats:
        lines.append("")
        lines.append("| 指标 | 值 |")
        lines.append("| --- | --- |")
        lines.append(f"| 新批次总行数 | {stats.get('total')} |")
        lines.append(f"| 规格组数 | {stats.get('n_groups')} |")
        lines.append(f"| 样本 ≥ stable_min 的规格组数 | {stats.get('n_stable_groups')} |")
        lines.append(f"| 样本 ≥ usable_min 的规格组数 | {stats.get('n_usable_groups')} |")
        lines.append(f"| 训练期已有组中覆盖 | {stats.get('n_overlap')} |")
        lines.append(f"| 新出现的规格组 | {stats.get('n_new_only')} |")
    lines.append("")

    # ── 2. 输入漂移 ──
    lines.append("## 2. 输入漂移检测（PSI）")
    for c in drift.get("conclusions", []):
        lines.append(f"- {c}")
    lines.append("")
    ov = drift.get("overall_df")
    if ov is not None and not ov.empty:
        lines.append("**整体 PSI Top 10（降序）**：")
        lines.append("")
        lines.append("| 特征 | PSI | 判断 |")
        lines.append("| --- | --- | --- |")
        for _, r in ov.head(10).iterrows():
            lines.append(f"| {r['特征']} | {r['PSI']:.3f} | {r['判断']} |")
    if drift.get("heatmap_path"):
        lines.append("")
        lines.append(f"![PSI 热图]({drift['heatmap_path']})")
    lines.append("")

    # ── 3. 预测侧监控 ──
    lines.append("## 3. 预测侧监控")
    for c in prediction.get("conclusions", []):
        lines.append(f"- {c}")
    lines.append("")
    ps = prediction.get("summary_df")
    if ps is not None and not ps.empty:
        lines.append("**预测 Δ 分布 vs 训练期真值 Δ**：")
        lines.append("")
        lines.append("| 表面 | 预测均值 | 真值均值 | 均值差 | PSI | 判断 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for _, r in ps.iterrows():
            lines.append(f"| {r['表面']} | {r['预测均值']:.3f} | {r['真值均值']:.3f} | "
                         f"{r['均值差(预测-真值)']:.3f} | {r['PSI']:.3f} | {r['PSI 判断']} |")
    if prediction.get("png_path"):
        lines.append("")
        lines.append(f"![预测 Δ 分布对比]({prediction['png_path']})")
    lines.append("")

    # ── 免责 ──
    lines.append("---")
    lines.append("**说明**：本报告三项评估均不把预测 Δ 当真值，仅用于判断分布形态是否异常。"
                 "实验室分析中心 CSV 到位后，请用完整 `merge.py` 结果再跑一次以作最终确认。")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


# ══════════════════════════════════════════════════════════════════════════════
#  main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description="新批次主表独立评估（覆盖度 + 输入漂移 + 预测侧）")
    parser.add_argument("--config", default=None, help="配置文件路径")
    args = parser.parse_args()

    if args.config:
        cfg_path = Path(args.config)
    else:
        task1_root = Path(__file__).resolve().parent.parent.parent  # tools/data_quality/ → tools/ → Task1/
        cfg_path = task1_root / "tools" / "data_quality" / "assess_config.yaml"

    if not cfg_path.exists():
        die(f"配置文件不存在: {cfg_path}")

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    task1_root = cfg_path.parent.parent.parent

    paths = cfg["paths"]
    new_path = (task1_root / paths["new_data"]).resolve()
    base_path = (task1_root / paths["baseline_train"]).resolve()
    model_dir = (task1_root / paths.get("model_dir", "result/trained_models")).resolve()
    out_dir = (task1_root / paths["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not new_path.exists():
        die(f"新数据文件不存在: {new_path}")
    if not base_path.exists():
        die(f"基线数据文件不存在: {base_path}")

    # 切到 Task1 根，方便 import tin_coating.* 模型
    os.chdir(str(task1_root))
    sys.path.insert(0, str(task1_root))

    log(f"新数据: {new_path}")
    log(f"基线  : {base_path}")
    log(f"模型  : {model_dir}")
    log(f"输出  : {out_dir}")

    log("\n读取数据...")
    new_df = pd.read_excel(new_path)
    base_df = pd.read_excel(base_path)
    log(f"  新批次: {len(new_df)} 行 × {len(new_df.columns)} 列")
    log(f"  基线  : {len(base_df)} 行 × {len(base_df.columns)} 列")

    assessments = cfg.get("assessments", {})
    run_cov = assessments.get("coverage", True)
    run_drift = assessments.get("input_drift", True)
    run_pred = assessments.get("prediction_monitor", True)

    coverage_result = {"conclusions": ["coverage 被禁用"], "stats": {}}
    drift_result = {"conclusions": ["input_drift 被禁用"], "overall_df": None, "matrix_df": None}
    pred_result = {"conclusions": ["prediction_monitor 被禁用"], "summary_df": None}

    if run_cov:
        coverage_result = assess_coverage(new_df, base_df, cfg["coverage"], out_dir)
    if run_drift:
        drift_result = assess_input_drift(new_df, base_df, cfg["input_drift"], out_dir)
    if run_pred:
        pred_result = assess_prediction(new_df, base_df, cfg["prediction_monitor"], out_dir)

    # ── 汇总报告 ──
    report_path = write_markdown_report(coverage_result, drift_result, pred_result, cfg_path, out_dir)
    log("\n" + "=" * 60)
    log(f"✅ 全部完成！Markdown 报告: {report_path}")
    log(f"   详细输出目录: {out_dir}")


if __name__ == "__main__":
    main()
