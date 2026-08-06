# CAPTAIN 后端服务

## 目录结构

```
backend/
├── app.py                 # Flask 主应用
├── requirements.txt       # Python 依赖
├── .env.example          # 环境变量示例
├── model/
│   ├── __init__.py
│   └── captain_model.py  # 模型接口（需要用户实现）
└── weights/              # 模型权重文件夹（需要创建）
```

## 快速开始

### 1. 安装依赖

```bash
cd backend
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件配置您的参数
```

### 3. 集成您的模型

编辑 `model/captain_model.py` 文件，实现以下函数：

- `_load_model()`: 加载模型权重
- `captain_model()`: 模型推理主函数

### 4. 启动服务

```bash
# 开发模式
python app.py

# 生产模式 (Linux/Mac)
gunicorn -w 4 -b 0.0.0.0:5000 app:app

# 生产模式 (Windows)
waitress-serve --port=5000 app:app
```

## API 接口

### 健康检查

- **GET** `/api/health`
- 返回服务状态

### 图像生成

- **POST** `/api/generate`
- 请求体 (JSON):
  ```json
  {
    "mode": "RS_INPAINT | RS_SEMANTIC_EDIT | RS_LAYOUT_GEN",
    "prompt": "提示词（包含图例信息）",
    "base_image": "Base64编码的原图",
    "semantic_map": "Base64编码的语义图",
    "legend": { "#FFFFFF": "building", "#00FF00": "vegetation" }
  }
  ```
- 返回:
  ```json
  {
    "success": true,
    "image_url": "data:image/png;base64,...",
    "semantic_url": "data:image/png;base64,..."
  }
  ```

### 获取模式列表

- **GET** `/api/modes`

## 模型接口说明

您的模型函数需要遵循以下签名：

```python
def captain_model(
    base_image: Optional[np.ndarray],  # (H, W, 3) uint8 或 None
    semantic_map: np.ndarray,          # (H, W, 3) uint8
    legend_json: Dict[str, str]        # {"#FF0000": "road", ...}
) -> Tuple[np.ndarray, np.ndarray]:    # (result_image, result_semantic)
```

## 注意事项

1. 模型权重文件应放置在 `weights/` 目录下
2. 确保 GPU 驱动和 CUDA 版本与深度学习框架兼容
3. 生产环境建议使用 Gunicorn 或 Waitress
4. 建议配置 Nginx 作为反向代理
