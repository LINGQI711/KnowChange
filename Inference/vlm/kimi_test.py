# test_kimi_image.py
import base64
import os
import httpx
import numpy as np
from PIL import Image
import io
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("MOONSHOT_API_KEY"),
    base_url="https://api.moonshot.cn/v1",
    timeout=httpx.Timeout(60.0, connect=10.0)
)

# ✅ 造一张 256x256 小图，quality=60 确保 < 50KB
img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
pil_img = Image.fromarray(img)
buffer = io.BytesIO()
pil_img.save(buffer, format="JPEG", quality=60)
img_bytes = buffer.getvalue()
b64 = base64.b64encode(img_bytes).decode('utf-8')
image_url = f"data:image/jpeg;base64,{b64}"

print(f"📦 图片大小: {len(img_bytes)//1024} KB")
print(f"📡 发送带图请求...")

completion = client.chat.completions.create(
    model="kimi-k2.6",
    messages=[
        {"role": "system", "content": "你是一个助手。"},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                },
                {
                    "type": "text",
                    "text": '请描述这张图片，并返回 JSON: {"status": "ok", "description": "..."}',
                },
            ],
        },
    ]
)
print("✅ 收到响应:")
print(completion.choices[0].message.content)
