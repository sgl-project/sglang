import base64
import io

from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

# A sign with two lines of text.
sign = Image.new("RGB", (800, 400), "white")
draw = ImageDraw.Draw(sign)
draw.text((90, 80), "OPEN 24 HOURS", fill="black", font=ImageFont.load_default(size=64))
draw.text(
    (90, 230),
    "Entrance on Pine Street",
    fill="black",
    font=ImageFont.load_default(size=40),
)

buffer = io.BytesIO()
sign.save(buffer, format="PNG")
image_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
    "ascii"
)

# The official spotting prompt: boxes are [xmin, ymin, xmax, ymax] on a 0-1000 scale.
prompt = (
    "检测并识别图中所有的文字行，请按从上到下、从左到右的阅读顺序进行识别。 "
    "输出格式为 JSON 数组，每个元素必须包含："
    '"box": [xmin, ymin, xmax, ymax]（坐标需归一化到 [0, 1000] 范围内）；'
    '"text": "识别出的文字内容"。 '
    "注意：请直接输出 JSON 数组，不要包含任何多余的描述性文字。"
)

response = client.chat.completions.create(
    model="tencent/HunyuanOCR",
    messages=[
        {"role": "system", "content": ""},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ],
        },
    ],
    temperature=0,
    max_tokens=1024,
)
print(response.choices[0].message.content)
