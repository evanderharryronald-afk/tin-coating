"""tools.master_only — 主表快速预处理（无副表）。

临时工具：当实验室分析中心 CSV 尚未准备好时，只对现场 ETL1 主表做 glob、
列名解析（含 rename_patch.yaml 更正）、keep_columns 裁剪、纵向拼接，
输出一份 master_raw.xlsx 供下游 clean.py / feature_engineering.py 快速试跑。

用法：
  python tools/master_only/master_extract.py                     # 默认读 master_extract_config.yaml
  python tools/master_only/master_extract.py --config <path>      # 显式指定
"""
