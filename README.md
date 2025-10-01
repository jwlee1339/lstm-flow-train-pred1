# LSTM 降雨逕流預測模型

本專案旨在利用長短期記憶（LSTM）神經網路，根據歷史降雨和流量數據，預測水庫的入流量（逕流）。專案包含完整的模型訓練、評估、預測腳本，並提供一個基於 FastAPI 的 API 服務，用於即時預測。

## 主要功能

*   **LSTM 模型**: 使用 PyTorch 建立一個多層的 LSTM 模型 (`FlowLSTM.py`)。
*   **穩健的訓練流程**:
    *   採用 **時間序列交叉驗證 (Time-Series Cross-Validation)** (`TimeSeriesSplit`) 進行可靠的模型效能評估。
    *   整合 **Early Stopping** 機制以防止模型過擬合。
    *   使用 **學習率排程器 (Learning Rate Scheduler)** (`ReduceLROnPlateau`) 動態調整學習率，提升訓練效率。
*   **迭代式預測**: 提供一個預測腳本 (`pred1.py`)，能夠執行多步提前（multi-step ahead）的滾動預測。
*   **API 部署**: 內建一個使用 FastAPI (`api.py`) 建立的 API 服務，可輕鬆部署並透過 HTTP 請求獲取預測結果。
*   **詳盡日誌記錄**: 為訓練和預測過程產生帶有時間戳的日誌檔案，確保實驗的可重現性。
*   **結果視覺化**: 自動產生損失曲線、觀測與預測對比圖、散點圖等多種圖表，方便結果分析。

## 專案結構

```
.
├── api.py                  # FastAPI 預測服務
├── FlowLSTM.py             # LSTM 模型定義
├── pred1.py                # 執行預測的腳本
├── requirements.txt        # 專案依賴套件
├── train1.py               # 模型訓練與評估主腳本
├── data/
│   ├── 2023pred1.csv       # 用於預測的樣本數據
│   └── 2024降雨逕流_filled.csv # 用於訓練與評估的數據
├── Result/                 # 輸出目錄 (日誌、圖表、預測結果)
└── src/
    ├── ModelEV.py          # 模型評估指標 (CE, COR 等)
    ├── plot_chart.py       # 繪圖工具函式
    └── utils.py            # 共用工具函式 (存檔、建立數據集)
```

## 安裝與設定

1.  **複製專案**
    ```bash
    git clone <your-repository-url>
    cd 01_lstm_pred1
    ```

2.  **建立並啟用虛擬環境** (建議)
    ```bash
    # 建立虛擬環境
    python -m venv venv

    # 在 Windows 上啟用
    .\venv\Scripts\activate

    # 在 macOS/Linux 上啟用
    source venv/bin/activate
    ```

3.  **安裝依賴套件**
    ```bash
    pip install -r requirements.txt
    ```

4.  **(可選) GPU 支援**
    如果您的機器配有支援 CUDA 的 NVIDIA GPU，請確保安裝了與您的驅動程式相容的 PyTorch 版本。您可以參考 PyTorch 官網 的指令來安裝。

## 使用方法

### 1. 訓練模型

執行 `train1.py` 腳本來開始模型的交叉驗證和最終訓練。

```bash
python train1.py
```

*   訓練參數（如 `lookback`, `num_epochs` 等）可在 `train1.py` 檔案頂部的 `inp_param` 字典中進行修改。
*   訓練完成後，會在專案根目錄下生成 `flow_prediction_model.pth` 模型檔案。
*   詳細的訓練日誌和損失曲線圖會儲存在 `Result/` 資料夾中。

### 2. 執行預測

使用 `pred1.py` 腳本對新的數據（預設為 `data/2023pred1.csv`）進行預測。

```bash
python pred1.py
```

*   此腳本會加載已訓練好的 `flow_prediction_model.pth`。
*   預測的配置（如預測時長）可在 `pred1.py` 的 `main()` 函式中修改。
*   預測日誌、結果對比圖和 CSV 檔案會儲存在 `Result/` 資料夾中。

### 3. 啟動 API 服務

執行以下指令來啟動 FastAPI 伺服器：

```bash
uvicorn api:app --reload
```

*   伺服器將在 `http://127.0.0.1:8000` 上運行。
*   `--reload` 參數會在您修改程式碼後自動重啟伺服器，適合開發階段。

#### 測試 API

伺服器啟動後，打開瀏覽器並訪問 http://127.0.0.1:8000/docs。您會看到一個互動式的 API 文件頁面 (Swagger UI)。

1.  點開 `/predict/` 端點，然後點擊 "Try it out"。
2.  在 "Request body" 中，輸入一個包含 `lookback` 筆數（預設為 12）觀測數據的 JSON 陣列。

    **請求範例**:
    ```json
    {
      "observations": [
        { "flow": 10.1, "rainfall": 0.0 },
        { "flow": 10.2, "rainfall": 0.0 },
        { "flow": 10.3, "rainfall": 0.1 },
        { "flow": 10.4, "rainfall": 0.2 },
        { "flow": 10.5, "rainfall": 0.5 },
        { "flow": 10.6, "rainfall": 1.0 },
        { "flow": 11.0, "rainfall": 0.8 },
        { "flow": 11.2, "rainfall": 0.4 },
        { "flow": 11.5, "rainfall": 0.2 },
        { "flow": 11.3, "rainfall": 0.1 },
        { "flow": 11.1, "rainfall": 0.0 },
        { "flow": 10.9, "rainfall": 0.0 }
      ]
    }
    ```
3.  點擊 "Execute"，即可在下方看到模型的預測結果。

    **回應範例**:
    ```json
    {
      "predicted_flow": 10.85
    }
    ```