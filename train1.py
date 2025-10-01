# D:\home\2_MIT\14_FromYaYun\2025環境部\LSTM\01_lstm_pred1\train1.py
# coding: utf-8

# 降雨逕流LSTM類神經網路模型
# - 模型訓練
# - 模型驗證
# - 採用shift 1小時觀測雨量為輸入值

# 分離模型訓練與預測流程
## 第一部分: 訓練模型並保存參數 (`train.py`)

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import time
import os
import logging
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import TimeSeriesSplit
from src.ModelEV import ModelTest
from src.plot_chart import plot_raw_rainfall_ts, plot_raw_ts, plot_ts, plot_xy, plot_loss_curve
from src.utils import SaveToTxt


#-----使用者參數
inp_param = {
    'n_splits': 5, # for Cross-Validation
    'raw_data_fn':'data/2024降雨逕流_filled.csv',
    'lookback' :12,
    'forecast_horizon': 1,
    'num_epochs': 50,
    'batch_size': 32
}
#-----

#----從檔案讀取降雨逕流觀測資料
def ReadData(data_path='data/2024降雨逕流_filled.csv'):
    # index,INFO_DATE,OBS_RAIN,Q_IN
    df = pd.read_csv(data_path)
    df = df.drop(columns='index')
    # 新增index
    df['date_column'] = pd.to_datetime(df['INFO_DATE'])
    df = df.set_index('date_column')
    logging.info(f"Successfully read data from {data_path}. Shape: {df.shape}")
    return df


def GetRainRunoffData(df:pd.DataFrame):
    """從pandas取出原始資料串列

    Args:
        df (pd.DataFrame): 從檔案讀取的原始資料pandad dataframe

    Returns:
        dict: _description_
    """
    raw_flow:np.ndarray = df['Q_IN'].to_numpy(dtype=float)
    raw_rainfall:np.ndarray = df['OBS_RAIN'].to_numpy(dtype=float)
    # print(raw_flow)
    # print(raw_rainfall)
    obstime:list = pd.to_datetime(df['INFO_DATE']).tolist() # type: ignore
    logging.info(f"Extracted raw flow, rainfall, and obstime. Total records: {len(obstime)}")
    # 繪製原始流量時間序列
    plot_raw_ts(obs_time=obstime, raw_flow=raw_flow, plot_show=False) # type: ignore

    basin_area = 303.0 # km^2

    # 繪製原始觀測雨量組體圖
    plot_raw_rainfall_ts(obs_time=obstime, raw_rainfall=raw_rainfall,
                         plot_show=False, basin_area=basin_area) # type: ignore
    return {'raw_flow':raw_flow, 'raw_rainfall':raw_rainfall, 'obstime':obstime}

#-----shift 
def add_shifted_rainfall_feature(df: pd.DataFrame, shift_hours: int) -> pd.DataFrame:
    """
    為DataFrame新增一個未來N小時的降雨特徵欄位。

    Args:
        df (pd.DataFrame): 包含 'OBS_RAIN' 欄位的原始DataFrame。
        shift_hours (int): 要向上移動的時數 (e.g., 1 for 1-hour ahead rainfall)。

    Returns:
        pd.DataFrame: 增加了 'fcstrain_1h' 欄位的DataFrame。
    """
    df[f'fcstrain_{shift_hours}h'] = df['OBS_RAIN'].shift(periods=-shift_hours, fill_value=0)
    return df
#-----


# 自定義轉換函數
def str_to_datetime_add_6h(s):
    dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")
    return dt + timedelta(hours=6)


def create_dataset(data, lookback, forecast_horizon):
    X, y = [], []
    for i in range(len(data) - lookback - forecast_horizon):
        X.append(data[i:(i + lookback)])
        y.append(data[(i + lookback):(i + lookback + forecast_horizon), 0])
    return np.array(X), np.array(y)


# 2. 數據預處理
def prepare_data(df:pd.DataFrame, scaler:MinMaxScaler, lookback:int=12, forecast_horizon:int=1):
    """
    準備訓練和測試數據集。
    1. 分割數據為訓練集和測試集。
    2. 在訓練集上擬合scaler，並用它來轉換訓練集和測試集，以防止數據洩漏。
    3. 創建時間序列數據集。
    4. 將數據轉換為PyTorch Tensors。
    """
    # 選擇特徵
    data = df[['Q_IN', 'fcstrain_1h']].values

    # 1. 先按比例分割原始數據，避免數據洩漏
    train_data, test_data = train_test_split(data, train_size=0.8, shuffle=False)

    # 2. 在訓練集上擬合scaler，並轉換訓練集和測試集
    scaled_train_data = scaler.fit_transform(train_data)
    scaled_test_data = scaler.transform(test_data)

    # 3. 為訓練集和測試集分別創建序列數據
    X_train, y_train = create_dataset(scaled_train_data, lookback, forecast_horizon)
    X_test, y_test = create_dataset(scaled_test_data, lookback, forecast_horizon)

    # 4. 轉換為 PyTorch Tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    logging.info(f"Original data count: {len(data)}")
    logging.info(f"Training data count: {len(train_data)}, Testing data count: {len(test_data)}")
    logging.info(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    logging.info(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
    return X_train, y_train, X_test, y_test


# 4. 訓練模型
from torch.utils.data import TensorDataset, DataLoader

from FlowLSTM import FlowLSTM
def Train(X_train: torch.Tensor, y_train: torch.Tensor, X_test: torch.Tensor, y_test: torch.Tensor,
          scaler: MinMaxScaler,
          lookback: int, forecast_horizon: int, num_epochs: int, batch_size: int):
    
    # 設置設備, 目前pytorch支援sm_90, 我的GPU版本 sm_120 太新 暫時改用cpu
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = 'cpu'
    logging.info(f"Using device: {device}")

    # 使用 DataLoader 進行批次處理
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False) # 時序數據通常不隨機排序
    
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = FlowLSTM(input_size=2, hidden_size=64, num_layers=2, output_size=forecast_horizon).to(device)
    criterion = nn.MSELoss()

    logging.info("--- Model Architecture ---")
    logging.info(f"Model: {model.__class__.__name__}")
    logging.info(f"Input Size: 2, Hidden Size: 64, Num Layers: 2, Output Size: {forecast_horizon}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # --- 學習率排程器 ---
    # 當驗證損失連續5個epoch沒有改善時，將學習率乘以0.1
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)

    train_loss_history = [] # 用於記錄每個 epoch 的 training loss
    val_loss_history = []   # 用於記錄每個 epoch 的 validation loss

    # --- Early Stopping 參數 ---
    patience = 20  # 如果驗證損失連續10個epoch沒有改善，就停止訓練
    min_delta = 0.00001 # 認定為「改善」的最小變動值
    best_val_loss = float('inf') # 記錄最佳的驗證損失
    patience_counter = 0 # 計算連續未改善的epoch次數
    best_model_state = None # 用於保存最佳模型的狀態
    best_epoch = 0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        # DataLoader 會自動處理批次劃分
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # --- 驗證階段 ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(test_loader)
        val_loss_history.append(avg_val_loss)

        logging.info(f'Epoch [{epoch+1:03d}/{num_epochs}], Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')

        # --- 更新學習率 ---
        scheduler.step(avg_val_loss)

        # --- Early Stopping 檢查 ---
        if avg_val_loss < best_val_loss - min_delta:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # 保存當前最佳模型的狀態
            best_model_state = model.state_dict()
            best_epoch = epoch + 1
            logging.info(f'Validation loss improved to {best_val_loss:.6f}. Saving model state.')
        else:
            patience_counter += 1
            # logging.debug(f'No improvement in validation loss for {patience_counter} epoch(s).') # Use debug for less important logs

        if patience_counter >= patience:
            logging.info(f'Early stopping triggered after {epoch + 1} epochs.')
            break

    # 繪製並儲存 loss 曲線圖
    plot_loss_curve(train_loss=train_loss_history, val_loss=val_loss_history, save_path='training_loss_curve.png')

    # 如果觸發了Early Stopping，加載最佳模型狀態
    logging.info(f"Best validation loss: {best_val_loss:.6f} at epoch {best_epoch}")
    if best_model_state:
        logging.info("Loading best model state for saving.")
        model.load_state_dict(best_model_state)

    # 保存模型和必要組件
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler_min': scaler.min_,
        'scaler_scale': scaler.scale_,
        'lookback': lookback,
        'forecast_horizon': forecast_horizon,
        'input_size': 2,
        'hidden_size': 64,
        'num_layers': 2,
        'output_size': forecast_horizon
    }, 'flow_prediction_model.pth')

    logging.info("模型訓練完成並已保存為 flow_prediction_model.pth")
    return model, train_loss_history, val_loss_history



# 還原
def inverse_transform(data, scaler:MinMaxScaler):
    dummy = np.zeros((len(data), 2))
    dummy[:,0] = data
    return scaler.inverse_transform(dummy)[:,0]


def main():
    # --- 設定日誌記錄 ---
    log_dir = "Result"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_filename = os.path.join(log_dir, f"training_{time.strftime('%Y%m%d-%H%M%S')}.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, 'w', 'utf-8'),
            logging.StreamHandler() # 同時輸出到控制台
        ]
    )
    logging.info("--- Starting Model Training with TimeSeries Cross-Validation ---")
    # 讀取檔案資料
    df = ReadData(data_path=inp_param['raw_data_fn'])
    # 製作1小時預測雨量特徵
    df = add_shifted_rainfall_feature(df, shift_hours=1)
    # 取得原始雨量流量原始資料串列
    data = GetRainRunoffData(df=df)
    obstime = data['obstime']
    raw_flow = data['raw_flow']
    raw_rainfall = data['raw_rainfall']
    
    lookback = inp_param['lookback']
    forecast_horizon = inp_param['forecast_horizon']
    
    # --- TimeSeries Cross-Validation ---
    n_splits = inp_param['n_splits']
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # 準備完整的數據集
    data_full = df[['Q_IN', 'fcstrain_1h']].values
    X_full, y_full = create_dataset(data_full, lookback, forecast_horizon)
    
    fold_metrics = []
    
    for fold, (train_index, val_index) in enumerate(tscv.split(X_full)):
        logging.info(f"========== FOLD {fold + 1}/{n_splits} ==========")
        
        # 1. 根據索引劃分數據
        X_train, X_val = X_full[train_index], X_full[val_index]
        y_train, y_val = y_full[train_index], y_full[val_index]
        
        # 2. 數據正規化 (重要：僅在訓練集上擬合scaler)
        scaler = MinMaxScaler()
        # scaler需要 (n_samples, n_features) 的形狀，所以我們先reshape
        num_train_samples = X_train.shape[0] * X_train.shape[1]
        scaler.fit(X_train.reshape(num_train_samples, X_train.shape[2]))
        
        # 應用scaler到訓練和驗證集
        X_train_scaled = scaler.transform(X_train.reshape(num_train_samples, X_train.shape[2])).reshape(X_train.shape)
        num_val_samples = X_val.shape[0] * X_val.shape[1]
        X_val_scaled = scaler.transform(X_val.reshape(num_val_samples, X_val.shape[2])).reshape(X_val.shape)
        
        # 3. 轉換為PyTorch Tensors
        X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.float32)
        X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.float32)
        
        # 4. 訓練模型
        num_epochs = inp_param['num_epochs']
        batch_size = inp_param['batch_size']
        model, _, _ = Train(X_train=X_train_t, y_train=y_train_t, X_test=X_val_t, y_test=y_val_t,
                            scaler=scaler, lookback=lookback, forecast_horizon=forecast_horizon,
                            num_epochs=num_epochs, batch_size=batch_size)
                            
        # 5. 在該摺疊的驗證集上評估
        model.eval()
        with torch.no_grad():
            test_predictions = model(X_val_t)
        
        y_true_h = inverse_transform(y_val_t.cpu().numpy()[:, 0], scaler=scaler)
        predictions_h = inverse_transform(test_predictions.cpu().numpy()[:, 0], scaler=scaler)
        
        model_eva = ModelTest(qo=y_true_h, preq=predictions_h)
        logging.info(f"Fold {fold + 1} Metrics: {model_eva}")
        fold_metrics.append(model_eva)

    # --- 交叉驗證結果匯總 ---
    logging.info("========== Cross-Validation Summary ==========")
    avg_metrics = {}
    for key in fold_metrics[0].keys():
        values = [m[key] for m in fold_metrics]
        avg_metrics[f'avg_{key}'] = np.mean(values)
        avg_metrics[f'std_{key}'] = np.std(values)
        logging.info(f"Metric '{key}': Mean = {np.mean(values):.4f}, Std = {np.std(values):.4f}")

    # --- 使用全部數據重新訓練最終模型 ---
    logging.info("========== Retraining on Full Dataset ==========")
    scaler_final = MinMaxScaler()
    X_train_all, y_train_all, _, _ = prepare_data(df=df, scaler=scaler_final, lookback=lookback, forecast_horizon=forecast_horizon)

    num_epochs = inp_param['num_epochs']
    batch_size = inp_param['batch_size']
    # 注意：在最終訓練中，我們使用全部數據作為訓練集，並將測試集設為與訓練集相同，
    # 因為Train函數需要它來計算loss，但Early Stopping和LR Scheduler在此階段意義不大。
    # 這裡的目標是得到一個在所有可用數據上訓練過的模型。
    Train(X_train=X_train_all, y_train=y_train_all, X_test=X_train_all, y_test=y_train_all,
          scaler=scaler_final, lookback=lookback, forecast_horizon=forecast_horizon,
          num_epochs=num_epochs, batch_size=batch_size)

if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    elapsed_time = end_time - start_time
    # 確保 logging 已經設定
    if logging.getLogger().hasHandlers():
        logging.info(f"--- Program finished. Total execution time: {elapsed_time:.2f} seconds ---")
    else:
        print(f"程式執行結束，總共耗時: {elapsed_time:.2f} 秒")