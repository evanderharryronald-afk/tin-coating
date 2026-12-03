"""
master_extract.py — 主表预处理（无副表 merge）。
------------------------------------------------
场景：实验室分析中心 CSV 未到齐时，只对现场 ETL1 主表做：
    1. glob 多月份 ProdcoilDataSReport.*
    2. 展开 4 行合并表头 → 生成语义列名（含 rename_patch.yaml 更正）
    3. 按 keep_columns（列字母）裁剪
    4. 纵向拼接 → master_raw.xlsx
    5. 复用 master_schema_cache.json 秒级加载表头结构
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml
from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string


# ══════════════════════════════════════════════════════════════════════════════
#  工具函数（与 merge.py 同源，保持与主表处理逻辑完全对齐）
# ══════════════════════════════════════════════════════════════════════════════

def log(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"⚠️  WARNING: {msg}", flush=True)


def die(msg: str) -> None:
    print(f"❌ ERROR: {msg}", flush=True)
    sys.exit(1)


def build_merge_map(ws) -> dict:
    """展开所有合并单元格：{(row, col): 左上角值}。"""
    m = {}
    for mr in ws.merged_cells.ranges:
        top_val = ws.cell(row=mr.min_row, column=mr.min_col).value
        for r in range(mr.min_row, mr.max_row + 1):
            for c in range(mr.min_col, mr.max_col + 1):
                m[(r, c)] = top_val
    return m


def get_val(ws, merge_map: dict, row: int, col: int):
    return merge_map.get((row, col), ws.cell(row=row, column=col).value)


def ffill(lst: list) -> list:
    result, last = [], None
    for v in lst:
        sv = str(v).strip() if v is not None else ''
        if sv:
            last = sv
        result.append(last)
    return result


def clean_str(s) -> str:
    if s is None:
        return ''
    return str(s).replace('\n', '').replace('\r', '').strip()


def detect_max_col(ws, merge_map: dict, header_row_start: int, header_row_end: int) -> int:
    """从合并单元格 map 和表头行直接取最大列号。"""
    max_col = max((c for r, c in merge_map.keys()
                   if header_row_start <= r <= header_row_end), default=0)
    for r in range(header_row_start, header_row_end + 1):
        for c in range(max_col, max_col + 20):
            v = ws.cell(row=r, column=c).value
            if v is not None and clean_str(v):
                max_col = max(max_col, c)
    return max_col


def generate_column_names(ws, merge_map: dict, max_col: int,
                          header_row_start: int, header_row_end: int) -> list:
    """生成主表所有列的最终列名（拼接 4 行合并表头）。"""
    n_header_rows = header_row_end - header_row_start + 1
    raw = []
    for offset in range(n_header_rows):
        raw.append([get_val(ws, merge_map, header_row_start + offset, c)
                    for c in range(1, max_col + 1)])

    filled = [ffill(row) for row in raw]

    col_names = []
    for i in range(max_col):
        parts = []
        for row in filled:
            sv = clean_str(row[i])
            if sv and (not parts or parts[-1] != sv):
                parts.append(sv)
        col_names.append('_'.join(parts) if parts else f'col_{i + 1:03d}')

    counts = Counter()
    final = []
    for name in col_names:
        counts[name] += 1
        final.append(f"{name}_{counts[name] - 1}" if counts[name] > 1 else name)
    return final


# ══════════════════════════════════════════════════════════════════════════════
#  主表 schema 解析（带本地缓存 + rename_patch.yaml 更正）
# ══════════════════════════════════════════════════════════════════════════════

def parse_master_schema(path: Path, keep_col_letters: list[str], base_dir: Path,
                        header_row_start: int, header_row_end: int) -> tuple:
    """展开合并单元格、生成列名、应用 rename_patch.yaml 更正，返回 keep_indices + 语义名 + 字母映射。"""
    log(f"📐 解析主表结构: {path.parent.name}/{path.name}")
    log("   展开合并单元格中...")
    wb = load_workbook(str(path), read_only=False, data_only=True)
    ws = wb.active
    merge_map = build_merge_map(ws)
    max_col = detect_max_col(ws, merge_map, header_row_start, header_row_end)
    log(f"   检测到 {max_col} 列")
    all_col_names = generate_column_names(ws, merge_map, max_col,
                                          header_row_start, header_row_end)
    wb.close()

    patch_path = base_dir / "rename_patch.yaml"
    if patch_path.exists():
        try:
            with open(patch_path, encoding='utf-8') as f:
                rename_patch = yaml.safe_load(f)
            if rename_patch and isinstance(rename_patch, dict):
                for idx, name in enumerate(all_col_names):
                    if name in rename_patch:
                        correct_name = rename_patch[name]
                        log(f"   🔧 列名更正：[{name}] -> [{correct_name}]")
                        all_col_names[idx] = correct_name
        except Exception as e:
            warn(f"加载 rename_patch.yaml 失败: {e}")

    keep_indices, selected_names, col_letter_map = [], [], {}
    for letter in keep_col_letters:
        letter = letter.strip().upper()
        idx = column_index_from_string(letter) - 1
        if idx >= max_col:
            die(f"列 {letter} 超出主表范围（共 {max_col} 列）")
        keep_indices.append(idx)
        col_letter_map[all_col_names[idx]] = letter

    selected_names = [all_col_names[i] for i in keep_indices]
    log(f"   ✅ 结构解析完成，保留 {len(keep_indices)} 列")
    return keep_indices, selected_names, col_letter_map


def get_master_schema_with_cache(master_path: Path, keep_col_letters: list[str],
                                 base_dir: Path,
                                 header_row_start: int, header_row_end: int) -> tuple:
    """带本地文件缓存的主表 schema 获取。config 变更 / rename_patch 变更会自动失效。"""
    cache_path = base_dir / "master_schema_cache.json"
    patch_path = base_dir / "rename_patch.yaml"

    patch_content = patch_path.read_text(encoding='utf-8') if patch_path.exists() else ""
    config_str = (f"{master_path.name}_{header_row_start}_{header_row_end}_"
                  f"{','.join(keep_col_letters)}_{patch_content}")
    config_hash = hashlib.md5(config_str.encode('utf-8')).hexdigest()

    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            if cache_data.get("config_hash") == config_hash:
                log("🚀 命中主表 schema 缓存（秒级加载）")
                return cache_data["keep_indices"], cache_data["selected_names"], cache_data["col_letter_map"]
        except Exception:
            warn("读取 schema 缓存失败，重新解析。")

    keep_indices, selected_names, col_letter_map = parse_master_schema(
        master_path, keep_col_letters, base_dir, header_row_start, header_row_end
    )
    try:
        cache_data = {
            "config_hash": config_hash,
            "keep_indices": keep_indices,
            "selected_names": selected_names,
            "col_letter_map": col_letter_map,
        }
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        log("💾 新 schema 已写入缓存。")
    except Exception as e:
        warn(f"写入 schema 缓存失败: {e}")

    return keep_indices, selected_names, col_letter_map


# ══════════════════════════════════════════════════════════════════════════════
#  主表读取与纵向拼接
# ══════════════════════════════════════════════════════════════════════════════

def load_master_data(path: Path, keep_indices: list[int], selected_names: list[str],
                     col_letter_map: dict, data_start_row: int) -> pd.DataFrame:
    """openpyxl read_only 引擎流式读数据行（跳过 1..data_start_row-1 表头）。"""
    log(f"📂 读取主表: {path.parent.name}/{path.name}")
    wb = load_workbook(str(path), read_only=True, data_only=True)
    ws = wb.active

    rows = []
    for row in ws.iter_rows(min_row=data_start_row, values_only=True):
        if all(v is None for v in row):
            break
        rows.append([row[i] if i < len(row) else None for i in keep_indices])

    wb.close()
    if not rows:
        die(f"{path.parent.name}/{path.name} 没有读取到任何数据行。")

    df = pd.DataFrame(rows, columns=selected_names)
    df.attrs['col_letter_map'] = col_letter_map
    log(f"   ✅ {len(df)} 行 × {len(df.columns)} 列")
    return df


def discover_master_paths(search_root: Path, pattern: str, filename_hint: str) -> list[Path]:
    """glob 多后缀：先按 pattern 搜 .xlsx，再补 .xls / .csv 同 stem，跳过 openpyxl 不兼容的。"""
    master_paths = []
    base_search = sorted(search_root.glob(pattern))

    if base_search and pattern.endswith('.xlsx'):
        master_paths.extend(base_search)
        for pat in (pattern[:-5] + '.xls', pattern[:-5] + '.csv'):
            for extra in sorted(search_root.glob(pat)):
                if extra.resolve() not in {bp.resolve() for bp in master_paths}:
                    master_paths.append(extra)
    else:
        master_paths = base_search

    skipped = [p for p in master_paths if p.suffix.lower() != '.xlsx']
    master_paths = [p for p in master_paths if p.suffix.lower() == '.xlsx']
    if skipped:
        warn(f"跳过非 .xlsx 主表（openpyxl 不兼容）: {[p.name for p in skipped]}")

    return master_paths


# ══════════════════════════════════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="主表预处理（无副表 merge）")
    parser.add_argument('--config', default=None, help="配置文件路径")
    args = parser.parse_args()

    # 默认路径：tools/master_only/master_extract_config.yaml
    if args.config:
        cfg_path = Path(args.config)
        task1_root = cfg_path.parent.parent.parent  # cfg 在 Task1/tools/master_only/
    else:
        task1_root = Path(__file__).resolve().parent.parent.parent  # master_only/ → tools/ → Task1/
        cfg_path = task1_root / "tools" / "master_only" / "master_extract_config.yaml"

    if not cfg_path.exists():
        die(f"配置文件不存在: {cfg_path}")

    with open(cfg_path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # schema_cache / rename_patch 仍在 Task1/ 根目录，复用 merge.py 那份

    master_cfg = cfg['master']
    search_root = (task1_root / master_cfg['search_root']).resolve()
    pattern = master_cfg.get('search_pattern', f"*/{master_cfg['filename']}")

    header_row_start = master_cfg.get('header_row_start', 11)
    header_row_end = master_cfg.get('header_row_end', 14)
    data_start_row = master_cfg.get('data_start_row', 15)
    keep_col_letters = master_cfg.get('keep_columns', [])

    if not keep_col_letters:
        die("keep_columns 为空，请至少指定一列。")

    master_paths = discover_master_paths(search_root, pattern, master_cfg['filename'])
    if not master_paths:
        die(f"在 {search_root} 下按 '{pattern}' 未找到任何 .xlsx 主表文件。")
    log(f"共找到 {len(master_paths)} 个 .xlsx 主表文件。")

    # base_dir 指向 Task1/ 根，这样 schema_cache / rename_patch 都复用 merge.py 的
    keep_indices, selected_names, col_letter_map = get_master_schema_with_cache(
        master_paths[0], keep_col_letters, task1_root,
        header_row_start, header_row_end,
    )

    all_results = []
    for p in master_paths:
        all_results.append(load_master_data(
            p, keep_indices, selected_names, col_letter_map, data_start_row,
        ))

    log(f"纵向拼接 {len(all_results)} 张主表...")
    final_df = pd.concat(all_results, ignore_index=True)
    final_df.attrs['col_letter_map'] = col_letter_map

    # 写出
    out_cfg = cfg.get('output', {})
    out_path = (task1_root / out_cfg.get('path', 'result/data/master_only/master_raw.xlsx')).resolve()
    out_sheet = out_cfg.get('sheet_name', 'Result')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    log(f"\n💾 写出: {out_path}")
    with pd.ExcelWriter(str(out_path), engine='openpyxl') as writer:
        final_df.to_excel(writer, sheet_name=out_sheet, index=False)

    log(f"\n✅ 完成！{len(final_df)} 行 × {len(final_df.columns)} 列")
    log(f"   耗时 {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()
