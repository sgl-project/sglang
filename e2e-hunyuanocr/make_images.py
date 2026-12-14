"""Synthetic OCR pages with known text and known line boxes.

Usage: python make_images.py OUT_DIR
Writes PNG files and OUT_DIR/manifest.json. Everything is seeded.
"""

import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Official HunyuanOCR-1.5 task prompts (inference/utils/tasks.py in the Tencent repo).
EXTRACT = "提取图中的文字。"
DOC_PARSE = (
    "提取文档图片中正文的所有信息用markdown格式表示，其中页眉、页脚部分忽略，表格用html格式表达，"
    "文档中公式用latex格式表示，按照阅读顺序组织进行解析。"
)
TABLE = "把图中的表格解析为HTML。"
SPOT_JSON = (
    "检测并识别图中所有的文字行，请按从上到下、从左到右的阅读顺序进行识别。 "
    "输出格式为 JSON 数组，每个元素必须包含："
    '"box": [xmin, ymin, xmax, ymax]（坐标需归一化到 [0, 1000] 范围内）；'
    '"text": "识别出的文字内容"。 '
    "注意：请直接输出 JSON 数组，不要包含任何多余的描述性文字。"
)

LATIN_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
CJK_FONTS = (
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
)
WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee "
    "zulu river stone market window garden silver copper thunder harbor meadow lantern "
    "bridge castle forest island journey kitchen ladder mirror needle orange pencil "
    "rocket saddle temple valley wagon yellow anchor basket candle dragon engine falcon"
).split()
CJK_LINES = (
    "腾讯混元文字识别模型",
    "今天天气晴朗适合出门散步",
    "订单编号 20261214 金额 358 元",
    "请在三个工作日内完成付款",
    "北京市海淀区中关村大街一号",
    "联系电话 010 6255 8899",
)


def find_font(paths):
    for path in paths:
        if Path(path).exists():
            return path
    return None


class Page:
    def __init__(self, size, font_path):
        self.size = size
        self.font_path = font_path
        self.img = Image.new("RGB", size, "white")
        self.draw = ImageDraw.Draw(self.img)
        self.lines = []

    def font(self, px):
        return ImageFont.truetype(self.font_path, size=px)

    def text(self, xy, text, px):
        font = self.font(px)
        self.draw.text(xy, text, fill="black", font=font)
        left, top, right, bottom = self.draw.textbbox(xy, text, font=font)
        width, height = self.size
        box = [
            round(1000 * left / width),
            round(1000 * top / height),
            round(1000 * right / width),
            round(1000 * bottom / height),
        ]
        self.lines.append({"text": text, "box": box})

    def fit_px(self, text, px, max_width):
        while px > 8 and self.draw.textlength(text, font=self.font(px)) > max_width:
            px -= 1
        return px


def words(rng, count):
    return " ".join(rng.choice(WORDS) for _ in range(count))


def number(rng, digits=4):
    return "".join(rng.choice("123456789") for _ in range(digits))


def page_lines(lines, size, font_path, margin=48):
    page = Page(size, font_path)
    width, height = size
    step = (height - 2 * margin) // len(lines)
    px = min(int(step * 0.6), 64)
    px = min(page.fit_px(line, px, width - 2 * margin) for line in lines)
    for index, line in enumerate(lines):
        page.text((margin, margin + index * step), line, px)
    return page


def page_two_columns(rng, font_path):
    page = Page((1400, 900), font_path)
    columns = [[f"{words(rng, 3)} {number(rng)}" for _ in range(9)] for _ in range(2)]
    for col, lines in enumerate(columns):
        for row, line in enumerate(lines):
            page.text((70 + col * 690, 70 + row * 84), line, 34)
    return page


def page_table(rng, font_path, rows=6, cols=4):
    page = Page((1100, 620), font_path)
    cell_w, cell_h, x0, y0 = 250, 90, 50, 40
    cells = []
    for r in range(rows + 1):
        y = y0 + r * cell_h
        page.draw.line((x0, y, x0 + cols * cell_w, y), fill="black", width=3)
    for c in range(cols + 1):
        x = x0 + c * cell_w
        page.draw.line((x, y0, x, y0 + rows * cell_h), fill="black", width=3)
    for r in range(rows):
        for c in range(cols):
            value = rng.choice(WORDS) if r == 0 else number(rng, 5)
            cells.append(value)
            page.text((x0 + c * cell_w + 24, y0 + r * cell_h + 22), value, 36)
    return page, cells


def page_scattered(rng, font_path, count=12):
    """Short labels at random spots: reading them needs both axes."""
    page = Page((1280, 960), font_path)
    slots = [(col, row) for row in range(6) for col in range(3)]
    rng.shuffle(slots)
    chosen = sorted(slots[:count], key=lambda slot: (slot[1], slot[0]))
    for col, row in chosen:
        x = 60 + col * 410 + rng.randint(0, 120)
        y = 50 + row * 150 + rng.randint(0, 60)
        page.text((x, y), f"{rng.choice(WORDS)} {number(rng, 3)}", 36)
    return page


def page_dense(rng, font_path):
    page = Page((1240, 1754), font_path)
    for row in range(44):
        page.text((70, 60 + row * 37), words(rng, 9) + " " + number(rng), 24)
    return page


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261214)
    latin = find_font(LATIN_FONTS)
    cjk = find_font(CJK_FONTS)
    if latin is None:
        raise SystemExit("no Latin TrueType font found; apt-get install fonts-dejavu-core")
    cases = []

    def add(name, pages, prompt, max_tokens=512, gt_text=None, order_free=False):
        files = []
        for index, page in enumerate(pages):
            file = f"{name}_{index}.png" if len(pages) > 1 else f"{name}.png"
            page.img.save(out / file)
            files.append(file)
        lines = [page.lines for page in pages]
        if gt_text is None:
            gt_text = "\n".join(line["text"] for page in pages for line in page.lines)
        cases.append(
            {
                "name": name,
                "images": files,
                "sizes": [list(page.size) for page in pages],
                "prompt": prompt,
                "max_tokens": max_tokens,
                "gt_text": gt_text,
                "gt_lines": lines,
                "order_free": order_free,
            }
        )

    add("line", [page_lines(["SGLANG 12345"], (640, 360), latin)], EXTRACT, 128)
    # Same size as "line": a prefix-cache hit on the other image would leak its text.
    add("line_b", [page_lines(["QWERTY 67890"], (640, 360), latin)], EXTRACT, 128)
    four = ["ALPHA 111", "BRAVO 222", "CHARLIE 333", "DELTA 444"]
    add("lines4", [page_lines(four, (640, 480), latin)], EXTRACT, 128)
    add("lines4_spot", [page_lines(four, (640, 480), latin)], SPOT_JSON, 512)
    para = [f"{words(rng, 8)} {number(rng)}" for _ in range(8)]
    add("para", [page_lines(para, (1100, 640), latin)], DOC_PARSE, 512)
    add("two_col", [page_two_columns(rng, latin)], DOC_PARSE, 768, order_free=True)
    table, cells = page_table(rng, latin)
    add("table", [table], TABLE, 768, gt_text="\n".join(cells))
    grid = [" ".join(number(rng) for _ in range(6)) for _ in range(12)]
    add("grid_numbers", [page_lines(grid, (1000, 900), latin)], EXTRACT, 768)
    scattered = page_scattered(rng, latin)
    add("scattered", [scattered], EXTRACT, 512, order_free=True)
    scattered_spot = Page(scattered.size, latin)
    scattered_spot.img, scattered_spot.lines = scattered.img, scattered.lines
    add("scattered_spot", [scattered_spot], SPOT_JSON, 1024, order_free=True)
    tall = [f"{rng.choice(WORDS)} {number(rng, 3)}" for _ in range(24)]
    add("tall", [page_lines(tall, (420, 1680), latin)], EXTRACT, 512)
    wide = [f"{words(rng, 10)} {number(rng)}" for _ in range(2)]
    add("wide", [page_lines(wide, (1800, 300), latin)], EXTRACT, 256)
    add("dense_page", [page_dense(rng, latin)], DOC_PARSE, 2048)
    if cjk is not None:
        add("cjk", [page_lines(list(CJK_LINES), (1000, 760), cjk)], EXTRACT, 256)
    big = [f"{words(rng, 6)} {number(rng)}" for _ in range(20)]
    add("big", [page_lines(big, (2048, 2896), latin)], EXTRACT, 768)
    first = page_lines(["ECHO 555", "GOLF 777"], (640, 480), latin)
    second = page_lines(["FOXTROT 666", "HOTEL 888"], (480, 640), latin)
    add("multi2", [first, second], EXTRACT, 128)
    cases.append(
        {
            "name": "text_only",
            "images": [],
            "sizes": [],
            "prompt": "请直接回答：一加一等于几？",
            "max_tokens": 32,
            "gt_text": "",
            "gt_lines": [],
            "order_free": True,
        }
    )
    manifest = {"cases": cases, "latin_font": latin, "cjk_font": cjk}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"{len(cases)} cases in {out}: {' '.join(case['name'] for case in cases)}")


if __name__ == "__main__":
    main(sys.argv[1])
