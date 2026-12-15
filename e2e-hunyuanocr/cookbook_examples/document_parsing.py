import base64
import io

from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

# A small page: a title, a sentence and a table.
page = Image.new("RGB", (1000, 520), "white")
draw = ImageDraw.Draw(page)
body = ImageFont.load_default(size=26)
draw.text(
    (60, 50), "Quarterly Report", fill="black", font=ImageFont.load_default(size=48)
)
draw.text((60, 140), "Revenue grew 12% over the last quarter.", fill="black", font=body)
rows = [
    ("Region", "Revenue", "Growth"),
    ("North", "1,240", "8%"),
    ("South", "980", "15%"),
]
for r, row in enumerate(rows):
    for c, cell in enumerate(row):
        x, y = 60 + c * 220, 220 + r * 60
        draw.rectangle((x, y, x + 220, y + 60), outline="black", width=2)
        draw.text((x + 16, y + 14), cell, fill="black", font=body)

buffer = io.BytesIO()
page.save(buffer, format="PNG")
image_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
    "ascii"
)

# The official document-parsing prompt; send it unchanged.
prompt = (
    "提取文档图片中正文的所有信息用markdown格式表示，其中页眉、页脚部分忽略，"
    "表格用html格式表达，文档中公式用latex格式表示，按照阅读顺序组织进行解析。"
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
    max_tokens=4096,
)
print(response.choices[0].message.content)
