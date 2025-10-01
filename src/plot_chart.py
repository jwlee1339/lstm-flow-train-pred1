# plot_chart.py
# 2025-05-20
# 繪製原始資料

import os
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# 繪製時間序列
def plot_raw_ts(obs_time:list[datetime], raw_flow:np.ndarray, output_dir="./Result", **kwargs):
    """繪製時間序列
    """

    fig = plt.figure(figsize=(18,6))
    plt.plot(obs_time, raw_flow, '-', label='flow') # type: ignore

    maxValue = raw_flow.max()
    minValue = raw_flow.min()
    totalVolume = raw_flow.sum() * 3600/1000000 # cms-hour * 3600 / 1,000,000

    plt.text(
        x=0.02, y=0.8,                        # 位置（相對坐標）
        s=f"Average Flow: {np.mean(raw_flow):.2f} CMS\nMax Value: {maxValue:.2f} CMS\nMin Value: {minValue:.2f} CMS\nTotal Runoff Volume: {totalVolume:.2f} MCM",  # Text content
        transform=plt.gca().transAxes,          # 坐标系转换
        bbox=dict(facecolor='white', alpha=0.8) # 白色背景框
    )

    # 取得 year
    year = obs_time[0].year
    title = f'{year} Feitsui Reservoir Catchment Observed Runoff Hydrograph'
    plt.title(title, fontsize=16)
    plt.xlabel('Datetime')
    plt.ylabel('Flow (CMS)')

    # 日期格式設定 '%m-%d %H:%M'
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%y/%m/%d'))
    plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=30))  # 每?小時一個標籤

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
     # 儲存至檔案
    if 'save_path' in kwargs:
        os.makedirs(output_dir, exist_ok=True)
        filename = kwargs['save_path']
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f'Saved to file: {filepath}')
    else:
        if 'plot_show' in kwargs and kwargs['plot_show']:
            plt.show()
    return


# 繪製時間序列
def plot_raw_rainfall_ts(obs_time:list[datetime], raw_rainfall:np.ndarray, output_dir="./Result", **kwargs):
    """繪製時間序列
    """

    fig = plt.figure(figsize=(18,6))
    plt.plot(obs_time, raw_rainfall, '-', label='Average Rainfall') # type: ignore

    basin_area = 0.0 # km^2
    if 'basin_area' in kwargs:
        basin_area = kwargs['basin_area']
        
    maxValue = raw_rainfall.max()
    minValue = raw_rainfall.min()
    rain_sum = raw_rainfall.sum()
    rain_vol = basin_area * 1000*1000 * rain_sum / 1000.0 # m^3
    total_rain_vol = rain_vol / 1000000 # MCM m^3

    plt.text(
        x=0.02, y=0.8,                        # 位置（相對坐標）
        s=f"Average Rainfall: {np.mean(raw_rainfall):.2f} MM\nMax Value: {maxValue:.2f} MM\nMin Value: {minValue:.2f} MM\nTotal Rainfall Volume: {total_rain_vol:.2f} MCM",  # Text content
        transform=plt.gca().transAxes,          # 坐标系转换
        bbox=dict(facecolor='white', alpha=0.8) # 白色背景框
    )

    # 取得 year
    year = obs_time[0].year
    title = f'{year} Feitsui Reservoir Catchment Observed Average Rainfall Hyetograph'
    plt.title(title, fontsize=16)
    plt.xlabel('Datetime')
    plt.ylabel('Rainfall (MM)')

    # 日期格式設定 '%m-%d %H:%M'
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%y/%m/%d'))
    plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=30))  # 每30天一個標籤

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # 儲存至檔案
    if 'save_path' in kwargs:
        os.makedirs(output_dir, exist_ok=True)
        filename = kwargs['save_path']
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f'Saved to file: {filepath}')
    else:
        if 'plot_show' in kwargs and kwargs['plot_show']:
            plt.show()
    return




# 繪製時間序列
def plot_ts(obs_time:list[datetime], raw_flow:np.ndarray, predictions:np.ndarray,
            forecast_horizon:int=5,output_dir="./Result", **kwargs):
    """繪製時間序列
    """

    fig = plt.figure(figsize=(18,6))
    plt.plot(obs_time, raw_flow, '-', label='Observed Flow') # type: ignore
    plt.plot(obs_time, predictions, '--', label='Predicted Flow') # type: ignore
    # 預報流量統計值
    maxValue = predictions.max()
    minValue = predictions.min()
    totalVolume = predictions.sum() * 3600/1000000 # cms-hour * 3600 / 1,000,000
    res = pearsonr(raw_flow, predictions)

    plt.text(
        x=0.02, y=0.8,                        # 位置（相對坐標）
        s=f"Predicted Average: {np.mean(predictions):.2f} CMS\nMax Value: {maxValue:.2f} CMS\nMin Value: {minValue:.2f} CMS\nTotal Runoff Volume: {totalVolume:.2f} MCM",  # Text content
        transform=plt.gca().transAxes,          # 坐标系转换
        bbox=dict(facecolor='white', alpha=0.8) # 白色背景框
    )
    year = obs_time[0].year
    title = f'{year} Feitsui Reservoir Catchment Inflow Validation'
    title += f"\nCorr.={res.statistic:.4f}" # type: ignore
    if 'CE' in kwargs:
        title += f",CE={kwargs['CE']:.2f}"
    if 'EQP' in kwargs:
        title += f",EQP={kwargs['EQP']:.2f}"

    plt.title(title, fontsize=18)
    plt.xlabel('Date')
    plt.ylabel('Flow (CMS)')

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

     # 儲存至檔案
    if 'save_path' in kwargs:
        os.makedirs(output_dir, exist_ok=True)
        filename = kwargs['save_path']
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f'Saved to file: {filepath}')
    else:
        plt.show()
    return


# 繪圖
def plot_xy(y_true:np.ndarray, predictions:np.ndarray, forecast_horizon:int=5,**kwargs):
    """繪製XY圖

    Args:
        y_true (np.ndarray):  觀測值(真值)
        predictions (np.ndarray): 預測值
        forecast_horizon (int, optional): 預報長度 Defaults to 5.
    """
    fig = plt.figure()

    plt.scatter(y_true, predictions, alpha=0.5)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--')
    plt.title(f'Observed vs. Predicted Values (Forecast Horizon: {forecast_horizon}h)')
    plt.xlabel('Observed Values')
    plt.ylabel('Predicted Values')
    plt.grid(True)

    plt.tight_layout()
    # 儲存至檔案
    if 'save_path' in kwargs:
        fig.savefig(kwargs['save_path'], dpi=300, bbox_inches='tight')
        print(f'Saved to file: {kwargs["save_path"]}')
    else:
        plt.show()
    return


def plot_loss_curve(train_loss: list, val_loss: list = None, output_dir="./Result", **kwargs):
    """
    繪製訓練過程中的損失曲線。

    Args:
        train_loss (list): 每個 epoch 的訓練損失列表。
        val_loss (list, optional): 每個 epoch 的驗證損失列表. Defaults to None.
        output_dir (str, optional): 輸出目錄. Defaults to "./Result".
    """
    fig = plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_loss) + 1)
    plt.plot(epochs, train_loss, 'b-o', label='Training Loss')
    if val_loss:
        plt.plot(epochs, val_loss, 'r-o', label='Validation Loss')

    plt.title('Model Training Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if 'save_path' in kwargs:
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, kwargs['save_path'])
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f'Loss curve saved to: {filepath}')
    else:
        plt.show()
    return

def plot_prediction_vs_observation(obs_df: pd.DataFrame, pred_df: pd.DataFrame, output_dir="./Result", **kwargs):
    """
    繪製觀測值與預測值的降雨逕流歷線圖。

    Args:
        obs_df (pd.DataFrame): 包含觀測流量 'flow' 和 'rainfall' 的 DataFrame，以 datetime 為索引。
        pred_df (pd.DataFrame): 包含預測流量 'pred_flow' 的 DataFrame，以 datetime 為索引。
        output_dir (str, optional): 輸出目錄. Defaults to "./Result".
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()

    # 繪製流量
    ax1.plot(obs_df.index, obs_df['flow'], '-', label='Observed Flow', color='#1f77b4')
    ax1.plot(pred_df.index, pred_df['pred_flow'], '--', label='Predicted Flow', color='#ff7f0e')
    
    max_flow_val = max(obs_df['flow'].max(), pred_df['pred_flow'].max()) * 1.2
    ax1.set_ylabel('Flow (CMS)', color='black', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='#1f77b4')
    ax1.set_ylim(bottom=0, top=max_flow_val)

    # 繪製降雨
    ax2.bar(obs_df.index, obs_df['rainfall'], width=0.03, color='#2ca02c', alpha=0.6, label='Rainfall (mm)')
    ax2.set_ylabel('Rainfall (mm)', color='black', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='#2ca02c')
    ax2.set_ylim(top=obs_df['rainfall'].max() * 4) # 讓降雨圖有足夠空間
    ax2.invert_yaxis()

    # 設定標題和標籤
    title = f"Runoff Prediction Result"
    if 'pred_hour' in kwargs:
        title += f" (Lead Time: {kwargs['pred_hour']}h)"
    if 'metrics' in kwargs:
        metrics = kwargs['metrics']
        title += f"\nCE={metrics.get('CE', 'N/A'):.2f}, COR={metrics.get('COR', 'N/A'):.4f}, EQP={metrics.get('EQP', 'N/A'):.2f}%"
    ax1.set_title(title, fontsize=16)
    ax1.set_xlabel('Datetime')

    # 設定圖例和網格
    fig.legend(loc='upper right', bbox_to_anchor=(0.9, 0.9))
    ax1.grid(True)
    fig.tight_layout()

    if 'save_path' in kwargs:
        filepath = os.path.join(output_dir, kwargs['save_path'])
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f'Chart saved to: {filepath}')
    else:
        plt.show()
    return
