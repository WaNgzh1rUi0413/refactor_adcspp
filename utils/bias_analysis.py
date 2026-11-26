import pandas as pd
import numpy as np
import os
import logging


def analyze_bid_data_numeric(csv_file_path, output_file='analysis_output_with_bias.csv'):
    """
    分析DSP竞价数据（新格式）：
    - 输入CSV无表头，列：column_id, bid_price, label, predict_winrate
    - 输出全为数值字段
    - price_bucket 输出为整数（如 10, 20, ..., 300），表示 [0,10), [10,20), ... 的右边界
    """

    # 读取数据，无表头
    df = pd.read_csv(csv_file_path, header=None, names=['column_id', 'bid_price', 'label', 'predict_winrate'])

    # 过滤 bid_price 在 [0, 300]
    df_filtered = df[(df['bid_price'] >= 0) & (df['bid_price'] <= 300)].copy()

    # 创建分桶：每10元一个桶
    bins = np.arange(0, 310, 10)  # [0, 10, 20, ..., 310]
    # 桶标签用右边界数值：10, 20, ..., 300
    labels = list(range(10, 310, 10))  # [10, 20, ..., 300]

    # 分桶
    df_filtered['price_bucket'] = pd.cut(
        df_filtered['bid_price'],
        bins=bins,
        labels=labels,  # 使用整数标签
        include_lowest=True,
        right=False
    )

    # 确保 price_bucket 是整数类型
    df_filtered = df_filtered.dropna(subset=['price_bucket'])
    df_filtered['price_bucket'] = df_filtered['price_bucket'].astype(int)

    # 分组统计
    grouped = df_filtered.groupby('price_bucket', observed=False).agg(
        total_count=('label', 'count'),
        winning_count=('label', 'sum'),
        avg_predict_winrate=('predict_winrate', 'mean')
    ).round(6)

    # 重置索引
    grouped = grouped.reset_index()

    # 计算真实竞胜率
    grouped['winning_rate'] = (grouped['winning_count'] / grouped['total_count']).round(6)

    # 计算 bias = 预估胜率 / 真实胜率 - 1
    grouped['bias'] = np.where(
        grouped['winning_rate'] > 0,
        grouped['avg_predict_winrate'] / grouped['winning_rate'] - 1,
        np.nan  # bias cannot be calculated when actual winning rate is 0
    )
    grouped['bias'] = grouped['bias'].round(6)

    # 最终列顺序（全部为数值列）
    result = grouped[['price_bucket', 'total_count', 'winning_count', 'winning_rate', 'avg_predict_winrate', 'bias']]

    # 保存为 CSV（不保存 index）
    result.to_csv(output_file, index=False, encoding='utf-8-sig')
    logging.info(f"Analysis completed. Results saved to: {output_file}")

    # 格式化输出预览（避免日志被 DataFrame 默认打印搞乱）
    preview_str = result.to_string(index=False, na_rep='NaN')
    logging.info("Analysis result preview:\n" + preview_str)

    return result


def get_unique_filename(filepath):
    """如果文件已存在，在文件名后缀+1"""
    if not os.path.exists(filepath):
        return filepath

    dir_name = os.path.dirname(filepath)
    file_name = os.path.splitext(os.path.basename(filepath))[0]
    file_ext = os.path.splitext(filepath)[1]

    counter = 1
    while True:
        new_filename = f"{file_name}_{counter}{file_ext}"
        new_filepath = os.path.join(dir_name, new_filename)
        if not os.path.exists(new_filepath):
            return new_filepath
        counter += 1