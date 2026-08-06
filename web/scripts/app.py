"""
CAPTAIN - 遥感影像智能成图与编辑平台 - Flask 后端服务

本模块提供了一个基于 Flask 的 Web 服务器，用于处理遥感影像的智能生成和编辑请求。
集成用户自训练的深度学习模型进行影像生成。

主要功能包括：
1. 智能重绘 (RS_INPAINT) - 基于遮罩和提示词对遥感影像进行局部重绘
2. 语义编辑 (RS_SEMANTIC_EDIT) - 根据语义地图修改遥感影像
3. 布局成图 (RS_LAYOUT_GEN) - 根据语义布局图生成真实遥感影像

版本: 2.1.0 - 增强版（添加优雅关闭和端口释放功能）
"""

import os
import io
import sys
import base64
import logging
import traceback
import signal
import atexit
import socket
import subprocess
import platform
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
from contextlib import contextmanager

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# ==================== 模型导入 ====================
# 导入用户自训练的模型函数
# 请根据实际模型文件路径修改导入语句
try:
    from API_Function_1 import RemoteSensingInpaintingAPI
    MODEL_LOADED = True
except ImportError as e:
    MODEL_LOADED = False
    print(f"导入失败，真实的错误信息是: {e}")  # <-- 关键这一句
    print("警告: 无法加载模型服务，使用模拟模式运行")


# ==================== 日志配置 ====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('/home/data03/pc/qyy/model/Gen_backup/captain_app.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


# ==================== Flask 应用初始化 ====================
app = Flask(
    __name__,
    static_folder='/home/data03/pc/qyy/model/Gen_backup/static',
    static_url_path=''
)

# CORS 配置
CORS(app, resources={
    r"/api/*": {
        "origins": "*",
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"]
    }
})

# ==================== 配置 ====================
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 最大请求大小 100MB
app.config['JSON_AS_ASCII'] = False  # 支持中文JSON

# ==================== 全局模型实例（懒加载）====================
# 模型服务实例，首次生成时才加载
_model_service = None
_model_loading = False  # 标记模型是否正在加载中


# ==================== 工具函数 ====================

def base64_to_image(base64_string: str) -> Image.Image:
    """
    将 Base64 编码的字符串转换为 PIL Image 对象
    
    Args:
        base64_string: Base64 编码的图像字符串，可包含 data:image 前缀
        
    Returns:
        PIL.Image.Image: 转换后的图像对象
        
    Raises:
        ValueError: 如果 Base64 字符串无效
    """
    try:
        # 移除 data URL 前缀（如果存在）
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        # 解码 Base64
        image_data = base64.b64decode(base64_string)
        
        # 创建 PIL Image
        image = Image.open(io.BytesIO(image_data))
        
        # 转换为 RGB（如果是 RGBA 或其他模式）
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        return image
        
    except Exception as e:
        raise ValueError(f"无效的 Base64 图像数据: {str(e)}")


def image_to_base64(image: Image.Image, format: str = 'PNG') -> str:
    """
    将 PIL Image 对象转换为 Base64 编码的 Data URL
    
    Args:
        image: PIL Image 对象
        format: 图像格式，默认 PNG
        
    Returns:
        str: Base64 编码的 Data URL
    """
    buffered = io.BytesIO()
    image.save(buffered, format=format)
    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    mime_type = f"image/{format.lower()}"
    return f"data:{mime_type};base64,{img_base64}"


def numpy_to_base64(arr: np.ndarray, format: str = 'PNG') -> str:
    """
    将 NumPy 数组转换为 Base64 编码的 Data URL
    
    Args:
        arr: NumPy 数组 (H, W, C) 或 (H, W)
        format: 图像格式，默认 PNG
        
    Returns:
        str: Base64 编码的 Data URL
    """
    # 确保数据类型正确
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (arr * 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
    
    image = Image.fromarray(arr)
    return image_to_base64(image, format)


def parse_json_legend(json_data: Optional[Dict]) -> Dict[str, str]:
    """
    解析 JSON 图例数据
    
    Args:
        json_data: JSON 格式的图例配置
        
    Returns:
        Dict[str, str]: 颜色到标签的映射
    """
    if not json_data:
        return {}
    
    # 支持多种 JSON 格式
    if isinstance(json_data, dict):
        # 格式1: {"#FFFFFF": "building", "#00FF00": "vegetation"}
        if all(k.startswith('#') for k in json_data.keys()):
            return json_data
        
        # 格式2: {"legend": [{"color": "#FFFFFF", "label": "building"}, ...]}
        if 'legend' in json_data:
            return {item['color']: item['label'] for item in json_data['legend']}
        
        # 格式3: {"colors": {"building": "#FFFFFF", ...}}
        if 'colors' in json_data:
            return {v: k for k, v in json_data['colors'].items()}
    
    return json_data if isinstance(json_data, dict) else {}


# ==================== 模型调用封装 ====================

# ==================== 模型配置 ====================
OUTPUT_DIR = "/home/data03/pc/qyy/model/Gen_backup/API_Test/Output"
JSONL_PATH = None
MODEL_CONFIG = {
    "unet": "/home/data03/pc/qyy/model/KnowChange/KnowChange_SD",
    "controltextnet": "/home/data03/pc/qyy/model/KnowChange/KnowChange_ControlNet_Text",
    "style_model": "/home/data03/pc/qyy/model/HySCDG/HySCDG_Inpainting",
    "t2l_base_model": "/home/data03/pc/qyy/model/FLUX.1-Fill-dev/AI-ModelScope/FLUX.1-Fill-dev",
    "t2l_checkpoint": "/home/data03/pc/qyy/model/KnowChange/M2I_Flux_lora"
}


def get_model_service():
    """
    获取模型服务实例（懒加载模式）
    
    首次调用时会加载模型，后续调用直接返回已加载的实例。
    
    Returns:
        RemoteSensingInpaintingAPI: 模型服务实例
    """
    global _model_service, _model_loading
    
    if _model_service is None:
        if not MODEL_LOADED:
            raise RuntimeError("模型模块未安装，无法加载模型")
        
        _model_loading = True
        logger.info("首次调用，开始加载模型...这可能需要几分钟时间")
        try:
            _model_service = RemoteSensingInpaintingAPI(model_config=MODEL_CONFIG)
            logger.info("模型加载完成！")
        finally:
            _model_loading = False
    
    return _model_service


def is_model_ready() -> bool:
    """
    检查模型是否已经加载完成
    
    Returns:
        bool: 模型是否已就绪
    """
    return _model_service is not None


def is_model_loading() -> bool:
    """
    检查模型是否正在加载中
    
    Returns:
        bool: 模型是否正在加载
    """
    return _model_loading


def call_captain_model(
    base_image: Optional[Image.Image],
    semantic_map: Image.Image,
    original_semantic_map:Image.Image,
    legend_config: Dict[str, str],
    mode: str,
    rect_mask: Optional[Image.Image] = None,
    region_prompt: str = ""
) -> Tuple[Image.Image, Image.Image]:
    """
    调用 CAPTAIN 深度学习模型进行图像生成
    
    Args:
        base_image: 原始遥感影像 (PIL Image)，在 LAYOUT_GEN 模式下可为 None
        semantic_map: 语义分割图 (PIL Image)
        legend_config: 颜色到类别的映射字典
        mode: 生成模式 (RS_INPAINT, RS_SEMANTIC_EDIT, RS_LAYOUT_GEN)
        rect_mask: 矩形区域mask (PIL Image, 灰度图)，虚线框内为255，外部为0
        region_prompt: 矩形区域的生成提示词
        
    Returns:
        Tuple[Image.Image, Image.Image]: (生成的真实影像, 生成影像的语义图)
    """
    if MODEL_LOADED:
        # ====== 获取模型服务实例（懒加载）======
        service = get_model_service()
        
        if mode == "RS_INPAINT":
            result = service.inference(
                image_input=base_image,
                semantic_input=semantic_map,
                class_map_json=legend_config,
                output_dir=OUTPUT_DIR,
                dataset_name="api_test_dataset",
                jsonl_path=JSONL_PATH
            )
        elif mode == "RS_SEMANTIC_EDIT":
            result = service.inference_from_image_semantic(
                base_image=base_image,
                semantic_input=semantic_map,
                original_semantic_input=original_semantic_map,
                class_map_json=legend_config,
                region_prompt=region_prompt,
                mask_input=rect_mask,
                output_dir=OUTPUT_DIR,
                jsonl_path=JSONL_PATH,
                dataset_name="api_test_dataset"
            )
        elif mode == "RS_LAYOUT_GEN":
            result = service.inference_from_semantic(
                semantic_input=semantic_map,
                class_map_json=legend_config,
                region_prompt=region_prompt,
                mask_input=rect_mask,
                dataset_name="api_test_dataset",
                output_dir=os.path.join(OUTPUT_DIR, "Task2_SemanticOnly"),
                jsonl_path=JSONL_PATH
            )
        else:
            raise ValueError(f"未知的生成模式: {mode}")
            
        result_image, result_semantic = result['image_url'] , result['semantic_mask_url']
        # 将模型输出转换回 PIL Image
        if isinstance(result_image, np.ndarray):
            result_image = Image.fromarray(result_image.astype(np.uint8))
        if isinstance(result_semantic, np.ndarray):
            result_semantic = Image.fromarray(result_semantic.astype(np.uint8))
            
    return result_image, result_semantic


# ==================== API 路由 ====================

@app.route('/')
def index():
    """主页路由 - 返回前端页面"""
    logger.info("访问主页")
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/api/model/status', methods=['GET'])
def model_status():
    """
    获取模型加载状态
    
    Returns:
        JSON: 模型状态信息
            - model_ready (bool): 模型是否已加载完成
            - model_loading (bool): 模型是否正在加载中
            - model_available (bool): 模型模块是否可用
    """
    return jsonify({
        "success": True,
        "model_ready": is_model_ready(),
        "model_loading": is_model_loading(),
        "model_available": MODEL_LOADED,
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """
    健康检查接口
    
    Returns:
        JSON: 服务状态信息
    """
    return jsonify({
        "status": "ok",
        "message": "CAPTAIN 后端服务运行正常",
        "version": "2.1.0",
        "model_loaded": MODEL_LOADED,
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/generate', methods=['POST'])
def generate():
    """
    遥感影像生成接口
    
    接收前端发送的图像生成请求，调用 CAPTAIN 模型进行影像合成。
    
    请求参数 (JSON):
        mode (str): 生成模式
            - "RS_INPAINT": 智能重绘模式
            - "RS_SEMANTIC_EDIT": 语义编辑模式  
            - "RS_LAYOUT_GEN": 布局成图模式
        generate_mode (str, optional): 生成输出模式
            - "all": 生成语义图和合成图（默认）
            - "semantic": 仅生成语义图
            - "image": 仅生成合成图
        base_image (str, optional): Base64 编码的原始遥感影像
        semantic_map (str): Base64 编码的语义地图（可能经过用户编辑）
        legend (dict, optional): JSON 图例配置
        rect_mask (str, optional): Base64 编码的矩形区域掩膜（灰度图，框内255，框外0）
        region_prompt (str, optional): 矩形区域的文本提示词
        
    Returns:
        JSON: 生成结果
            - success (bool): 是否成功
            - image_url (str, optional): 生成的真实影像 (Base64 Data URL)，generate_mode为"semantic"时为null
            - semantic_url (str, optional): 生成影像的语义图 (Base64 Data URL)，generate_mode为"image"时为null
            - error (str, optional): 错误信息
    """
    try:
        # ====== 1. 解析请求数据 ======
        data = request.get_json()
        
        if not data:
            logger.warning("收到空请求")
            return jsonify({
                "success": False,
                "error": "请求数据为空"
            }), 400
        
        # 提取参数
        mode = data.get('mode', 'RS_INPAINT')
        generate_mode = data.get('generate_mode', 'all')  # 新增：生成输出模式
        base_image_b64 = data.get('base_image')
        semantic_map_b64 = data.get('semantic_map')
        original_semantic_map_b64 = data.get('original_semantic_map')  # 新增：原始语义图（未编辑的）
        legend_config = data.get('legend', {})
        rect_mask_b64 = data.get('rect_mask')  # 新增：矩形区域掩膜
        region_prompt = data.get('region_prompt', '')  # 新增：区域文本提示
        
        logger.info(f"收到生成请求 - 模式: {mode}, 生成输出模式: {generate_mode}")
        if rect_mask_b64:
            logger.info(f"包含矩形区域掩膜")
        if region_prompt:
            logger.info(f"区域提示词: {region_prompt}")
        if original_semantic_map_b64:
            logger.info(f"包含原始语义图（未编辑）")
        
        # ====== 2. 参数验证 ======
        valid_modes = ['RS_INPAINT', 'RS_SEMANTIC_EDIT', 'RS_LAYOUT_GEN']
        if mode not in valid_modes:
            return jsonify({
                "success": False,
                "error": f"无效的生成模式: {mode}"
            }), 400
        
        # 验证必要参数
        if mode != 'RS_LAYOUT_GEN' and not base_image_b64:
            return jsonify({
                "success": False,
                "error": "该模式需要上传遥感原图"
            }), 400
        
        if not semantic_map_b64:
            return jsonify({
                "success": False,
                "error": "请上传语义地图"
            }), 400
        # ====== 3. 图像预处理 ======
        # 转换 Base64 到 PIL Image
        semantic_map = base64_to_image(semantic_map_b64)
        base_image = base64_to_image(base_image_b64) if base_image_b64 else None
        original_semantic_map = base64_to_image(original_semantic_map_b64) if original_semantic_map_b64 else None  # 新增：原始语义图
        rect_mask = base64_to_image(rect_mask_b64) if rect_mask_b64 else None  # 新增：转换矩形掩膜
        
        logger.info(f"图例配置: {legend_config}")
        logger.info(f"语义图尺寸: {semantic_map.size}")
        if base_image:
            logger.info(f"原图尺寸: {base_image.size}")
        if original_semantic_map:
            logger.info(f"原始语义图尺寸: {original_semantic_map.size}")
        if rect_mask:
            logger.info(f"矩形掩膜尺寸: {rect_mask.size}")
        
        # ====== 4. 调用模型生成 ======
        result_image_, result_semantic_ = call_captain_model(
            base_image=base_image,
            semantic_map=semantic_map,
            original_semantic_map=original_semantic_map,  # 新增：传递原始语义图
            legend_config=legend_config,
            mode=mode,
            rect_mask=rect_mask,
            region_prompt=region_prompt
        )
        
        # 检查模型返回结果
        logger.info(f"模型返回 - result_image 类型: {type(result_image_)}, result_semantic 类型: {type(result_semantic_)}")
        if result_image_ is None:
            logger.warning("模型返回的 result_image 为 None")
        if result_semantic_ is None:
            logger.warning("模型返回的 result_semantic 为 None")
        
        # ====== 5. 转换输出为 Base64（根据 generate_mode 决定返回内容）======
        result_image_url = None
        result_semantic_url = None
        
        if generate_mode in ['all', 'image']:
            if result_image_ is not None:
                result_image_url = image_to_base64(result_image_)
                logger.info(f"生成 result_image_url 长度: {len(result_image_url) if result_image_url else 0}")
            else:
                logger.warning(f"generate_mode={generate_mode} 但 result_image_ 为 None")
        
        if generate_mode in ['all', 'semantic']:
            if result_semantic_ is not None:
                result_semantic_url = image_to_base64(result_semantic_)
                logger.info(f"生成 result_semantic_url 长度: {len(result_semantic_url) if result_semantic_url else 0}")
            else:
                logger.warning(f"generate_mode={generate_mode} 但 result_semantic_ 为 None")
        
        logger.info(f"影像生成成功 - 输出模式: {generate_mode}")
        
        # ====== 6. 返回结果 ======
        return jsonify({
            "success": True,
            "image_url": result_image_url,
            "semantic_url": result_semantic_url,
            "generate_mode": generate_mode
        })
        
    except ValueError as ve:
        logger.error(f"参数错误: {str(ve)}")
        return jsonify({
            "success": False,
            "error": str(ve)
        }), 400
        
    except Exception as e:
        logger.exception(f"生成过程中发生错误: {str(e)}")
        return jsonify({
            "success": False,
            "error": f"服务器内部错误: {str(e)}"
        }), 500


@app.route('/api/modes', methods=['GET'])
def get_modes():
    """获取支持的生成模式列表"""
    modes = [
        {
            "id": "RS_INPAINT",
            "name": "智能重绘 (Inpainting)",
            "description": "基于遮罩对遥感影像进行局部重绘"
        },
        {
            "id": "RS_SEMANTIC_EDIT", 
            "name": "语义编辑 (Semantic Edit)",
            "description": "根据修改后的语义地图重新生成对应的真实遥感影像"
        },
        {
            "id": "RS_LAYOUT_GEN",
            "name": "布局成图 (Layout Generation)",
            "description": "仅根据语义布局图生成全新的真实遥感影像"
        }
    ]
    
    return jsonify({
        "success": True,
        "modes": modes
    })


@app.route('/api/model/info', methods=['GET'])
def model_info():
    """获取模型信息"""
    return jsonify({
        "success": True,
        "model_name": "CAPTAIN",
        "model_loaded": MODEL_LOADED,
        "supported_input_formats": ["PNG", "JPEG", "BMP"],
        "output_format": "PNG",
        "max_image_size": 1024
    })


# ==================== 错误处理 ====================

@app.errorhandler(404)
def not_found(error):
    """404 错误处理"""
    return jsonify({
        "success": False,
        "error": "请求的资源不存在"
    }), 404


@app.errorhandler(413)
def request_entity_too_large(error):
    """请求体过大错误处理"""
    return jsonify({
        "success": False,
        "error": "上传的文件过大，请限制在100MB以内"
    }), 413


@app.errorhandler(500)
def internal_error(error):
    """500 错误处理"""
    return jsonify({
        "success": False,
        "error": "服务器内部错误，请稍后重试"
    }), 500


# ==================== 应用启动 ====================

if __name__ == '__main__':
    # 从环境变量获取配置
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    
    logger.info("=" * 50)
    logger.info("CAPTAIN 遥感影像智能成图与编辑平台")
    logger.info("=" * 50)
    logger.info(f"服务地址: http://{host}:{port}")
    logger.info(f"模型状态: {'已加载' if MODEL_LOADED else '模拟模式'}")
    logger.info(f"调试模式: {'开启' if debug else '关闭'}")
    logger.info("=" * 50)
    
    app.run(host=host, port=port, debug=debug)
