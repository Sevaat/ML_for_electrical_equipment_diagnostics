import os
from pathlib import Path
import pandas as pd
import numpy as np


def convert_gluonts_to_dataframe(path, max_rows=None):
    """Конвертирует GluonTS формат ETDataset в плоский DataFrame"""
    df_raw = pd.read_parquet(path)

    if max_rows:
        df_raw = df_raw.head(max_rows)

    all_data = []

    for idx, row in df_raw.iterrows():
        target = row['target']
        dynamic_feats = row['feat_dynamic_real']
        start_date = row['start']
        item_id = row['item_id']

        # Создаем временные метки (почасовые)
        timestamps = pd.date_range(start=start_date, periods=len(target), freq='h')

        for t in range(len(target)):
            record = {
                'timestamp': timestamps[t],
                'item_id': item_id,
                'oil_temperature': target[t],  # переименовали для ясности
            }

            # Добавляем 6 признаков нагрузки
            record['high_fullload'] = dynamic_feats[0][t]
            record['high_lessload'] = dynamic_feats[1][t]
            record['middle_fullload'] = dynamic_feats[2][t]
            record['middle_lessload'] = dynamic_feats[3][t]
            record['low_fullload'] = dynamic_feats[4][t]
            record['low_lessload'] = dynamic_feats[5][t]

            all_data.append(record)

    df = pd.DataFrame(all_data)

    # Добавляем временные признаки для модели
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    return df


if __name__ == '__main__':
    filepath = str(Path(__file__).resolve().parent / "data")
    name = 'm1'

    print(f"📁 Загрузка данных из: {filepath}")
    print(f"Файлы: {os.listdir(filepath)}\n")

    # Конвертируем train
    print("🔄 Конвертация train (история)...")
    df_train = convert_gluonts_to_dataframe(f"{filepath}/{name}_train.parquet")
    print(f"   Форма: {df_train.shape}")
    print(f"   Период: {df_train['timestamp'].min()} → {df_train['timestamp'].max()}")
    df_train.to_csv(f"{filepath}/{name}_train.csv", index=False)
    del df_train

    # Конвертируем validation
    print("\n🔄 Конвертация validation (окна для валидации)...")
    df_val = convert_gluonts_to_dataframe(f"{filepath}/{name}_validation.parquet")
    print(f"   Форма: {df_val.shape}")
    df_val.to_csv(f"{filepath}/{name}_validation.csv", index=False)
    del df_val

    # Конвертируем test
    print("\n🔄 Конвертация test (окна для теста)...")
    df_test = convert_gluonts_to_dataframe(f"{filepath}/{name}_test.parquet")
    print(f"   Форма: {df_test.shape}")
    df_test.to_csv(f"{filepath}/{name}_test.csv", index=False)
    del df_test