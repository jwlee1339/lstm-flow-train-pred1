# utils.py
# 2025-05-20
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def save_prediction_to_txt(df:pd.DataFrame, filename:str, header=None, output_dir="./Result"):
    """儲存預測結果到文字檔案

    Args:
        df (pd.DataFrame): _description_
        filename (str): 檔案名稱
        header (str, optional): 標題. Defaults to None.
        output_dir (str, optional): _description_. Defaults to "./Result".
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            if header:
                f.write(f"{header}\n")
            # 逐行写入时间戳与预测值
            for timestamp, level in df.itertuples():
                f.write(f"{timestamp.strftime('%Y-%m-%d %H:%M')},{level:.2f}\n")
        print(f"預測結果已保存至 {filename}")
    except Exception as e:
        print(f"保存失敗: {str(e)}")
    return

        
def SaveToTxt(obstime:np.ndarray, y_true:np.ndarray, predictions:np.ndarray, filename:str, header=None, output_dir="./Result"):
    """儲存到文字檔案

    Args:
        y_true (np.ndarray): 觀測值
        predicions(np.ndarray): 預測值
        filename (str): 檔案名稱
        header (str, optional): 標題. Defaults to None.
        output_dir (str, optional): _description_. Defaults to "./Result".
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            if header:
                f.write(f"{header}\n")
            # 逐行寫入資料
            index = 1
            for t, value1, value2 in zip(obstime, y_true, predictions):
                f.write(f"{index},{t},{value1:.2f},{value2:.2f}\n")
                index +=1
        print(f"預測結果已保存至 {filename}")
    except Exception as e:
        print(f"保存失敗: {str(e)}")
        
        
def SavePredToTxt(obstime:np.ndarray, predictions:np.ndarray, filename:str, header=None, output_dir="./Result"):
    """儲存預測結果到文字檔案

    Args:
        obstime (np.ndarray): 觀測值
        predicions(np.ndarray): 預測值
        filename (str): 檔案名稱
        header (str, optional): 標題. Defaults to None.
        output_dir (str, optional): _description_. Defaults to "./Result".
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            if header:
                f.write(f"{header}\n")
            # 逐行寫入資料
            index = 1
            s=''
            for time in obstime:
                s = f'{time} '
                for pred in predictions:
                    s += f'{pred:9.2f} '
                f.write(f"{index+1:3} {s}\n")
                index +=1
        print(f"預測結果已保存至 {filename}")
    except Exception as e:
        print(f"保存失敗: {str(e)}")
        
        
# Save to CSV text file
def SaveObsPredToCSV(df_to_save: pd.DataFrame, filename: str, output_dir="./Result", **kwargs):
    """將包含觀測值和預測值的 DataFrame 儲存到 CSV 檔案。

    Args:
        df_to_save (pd.DataFrame): 要儲存的 DataFrame，索引應為 datetime。
        filename (str): 輸出的檔案名稱。
        output_dir (str, optional): 輸出目錄。 Defaults to "./Result".
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        # 使用 pandas 內建的 to_csv 方法，更有效率
        df_to_save.to_csv(filepath, float_format='%.2f')
        print(f"Prediction results saved to {filepath}")
    except Exception as e:
        print(f"Failed to save CSV: {str(e)}")
        

def AddHoursToArray(obstime_test:np.ndarray, hours_add:int=6):
    """ndarray 字串轉換為datetime, 並加上6小時

    Args:
        obstime_test (np.ndarray): _description_

    Returns:
        np.ndarray: 日期時間ndarray串列
    """
    # 假設 ndarray 中的日期時間格式為 "%Y-%m-%d %H:%M:%S.%f"
    # date_strs = np.array(['2025-05-20 08:30:00.1', '2025-05-21 15:45:00.2'])

    # 自定義轉換函數
    def str_to_datetime_add_6h(s):
        # dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        return dt + timedelta(hours=hours_add)

    # 向量化操作轉換並增加時間
    vectorized_func = np.vectorize(str_to_datetime_add_6h)
    result_datetimes = vectorized_func(obstime_test)

    # print("轉換後結果:", result_datetimes)
    return result_datetimes

def create_dataset(data, lookback, forecast_horizon):
    """從時間序列數據創建監督式學習的數據集"""
    X, y = [], []
    for i in range(len(data) - lookback - forecast_horizon + 1):
        X.append(data[i:(i + lookback)])
        # 目標 y 只需要流量，即第0個特徵
        y.append(data[(i + lookback):(i + lookback + forecast_horizon), 0])
    return np.array(X), np.array(y)