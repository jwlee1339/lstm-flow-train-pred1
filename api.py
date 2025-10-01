from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, conlist
from typing import List
import torch
import numpy as np
from sklearn.preprocessing import MinMaxScaler

from FlowLSTM import FlowLSTM

# --- 1. 初始化應用程式與模型 ---

# 創建 FastAPI 應用實例
app = FastAPI(
    title="Flow Prediction API",
    description="An API to predict future water flow using a trained LSTM model.",
    version="1.0.0"
)

# 全域變數，用於在啟動時加載模型
model_artifacts = {}

@app.on_event("startup")
def load_model_and_scaler():
    """在 API 服務啟動時，加載模型和相關組件"""
    model_path = 'flow_prediction_model.pth'
    try:
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
        
        # 加載模型架構並載入權重
        model = FlowLSTM(
            input_size=checkpoint.get('input_size', 2), # 提供預設值以防舊模型沒有儲存
            hidden_size=checkpoint.get('hidden_size', 64),
            num_layers=checkpoint.get('num_layers', 2),
            output_size=checkpoint.get('output_size', 1)
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval() # 設置為評估模式

        # 重建 Scaler
        scaler = MinMaxScaler()
        scaler.min_ = checkpoint['scaler_min']
        scaler.scale_ = checkpoint['scaler_scale']

        # 將加載的物件存儲在全域字典中
        model_artifacts['model'] = model
        model_artifacts['scaler'] = scaler
        model_artifacts['lookback'] = checkpoint['lookback']
        
        print(f"Model {model_path} loaded successfully.")
        print(f"Model lookback: {model_artifacts['lookback']}")

    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        # 在這種情況下，您可以選擇讓應用程式崩潰或以禁用狀態運行
        model_artifacts['model'] = None

# --- 2. 定義 API 的數據模型 ---

class Observation(BaseModel):
    """單一時間點的觀測數據"""
    flow: float = Field(..., example=15.5, description="Observed flow (Q_IN) in CMS")
    rainfall: float = Field(..., example=0.5, description="Shifted 1-hour forecast rainfall (fcstrain_1h) in mm")

class PredictionInput(BaseModel):
    """API 預測的輸入模型"""
    # 使用 conlist 來限制列表長度
    observations: List[Observation] = Field(..., description="A list of recent observations. The length must match the model's lookback window.")

class PredictionOutput(BaseModel):
    """API 預測的輸出模型"""
    predicted_flow: float = Field(..., example=16.2, description="The predicted flow for the next hour in CMS.")


# --- 3. 創建 API 端點 ---

@app.post("/predict/", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    """
    接收最近的觀測數據並回傳下一小時的流量預測。
    """
    if not model_artifacts.get('model'):
        raise HTTPException(status_code=503, detail="Model is not loaded. The service is unavailable.")

    model = model_artifacts['model']
    scaler = model_artifacts['scaler']
    lookback = model_artifacts['lookback']

    # 驗證輸入數據的長度是否符合模型要求
    if len(input_data.observations) != lookback:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid number of observations. Expected {lookback}, but got {len(input_data.observations)}."
        )

    # 將 Pydantic 模型轉換為 NumPy 陣列
    # 順序必須是 [flow, rainfall]，與訓練時的 ['Q_IN', 'fcstrain_1h'] 一致
    input_array = np.array([[obs.flow, obs.rainfall] for obs in input_data.observations])

    # 數據預處理：正規化
    scaled_input = scaler.transform(input_array)
    
    # 轉換為 PyTorch Tensor
    input_tensor = torch.tensor(scaled_input, dtype=torch.float32).unsqueeze(0)

    # 模型預測
    with torch.no_grad():
        scaled_prediction = model(input_tensor).cpu().numpy()[0]

    # 結果後處理：反正規化
    # 創建一個假的二維陣列來反轉流量值
    dummy_array = np.zeros((len(scaled_prediction), 2))
    dummy_array[:, 0] = scaled_prediction
    prediction = scaler.inverse_transform(dummy_array)[0, 0]

    return {"predicted_flow": prediction}