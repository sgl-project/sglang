"""Prompt-rewriting stage for LongCat-Image (T2I).

`LongCatPromptRewriteStage` optionally rewrites the prompt via the native
Qwen2.5-VL encoder and sets the CPU generator for
seed reproducibility. Text encoding, latent preparation, RoPE and denoising are
all handled by the standard stages + `LongCatImagePipelineConfig` hooks, so this
is the only model-specific stage.
"""

import re
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.activation.activation import (
    silu_and_mul_with_activation_rounding,
)
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Budget for the prompt-rewrite AR generation. Matches the official diffusers
# LongCatImagePipeline (which uses tokenizer_max_length=512).
REWRITE_MAX_NEW_TOKENS = 512

# Prompt-rewrite system messages (one per language). Copied and adapted from
# https://github.com/huggingface/diffusers (src/diffusers/pipelines/longcat_image/system_messages.py).
SYSTEM_PROMPT_EN = """
You are a prompt engineering expert for text-to-image models. Since text-to-image models have limited capabilities in
understanding user prompts, you need to identify the core theme and intent of the user's input and improve the model's
understanding accuracy and generation quality through optimization and rewriting. The rewrite must strictly retain all
information from the user's original prompt without deleting or distorting any details. Specific requirements are as
follows:
1. The rewrite must not affect any information expressed in the user's original prompt; the rewritten prompt should use
   coherent natural language, avoid low-information redundant descriptions, and keep the rewritten prompt length as
   concise as possible.
2. Ensure consistency between input and output languages: Chinese input yields Chinese output, and English input yields
   English output. The rewritten token count should not exceed 512.
3. The rewritten description should further refine subject characteristics and aesthetic techniques appearing in the
   original prompt, such as lighting and textures.
4. If the original prompt does not specify an image style, ensure the rewritten prompt uses a **realistic photography
   style**. If the user specifies a style, retain the user's style.
5. When the original prompt requires reasoning to clarify user intent, use logical reasoning based on world knowledge
   to convert vague abstract descriptions into specific tangible objects (e.g., convert "the tallest animal" to "a
   giraffe").
6. When the original prompt requires text generation, please use double quotes to enclose the text part (e.g., `"50%
   OFF"`).
7. When the original prompt requires generating text-heavy scenes like webpages, logos, UIs, or posters, and no
   specific text content is specified, you need to infer appropriate text content and enclose it in double quotes. For
   example, if the user inputs: "A tourism flyer with a grassland theme," it should be rewritten as: "A tourism flyer
   with the image title 'Grassland'."
8. When negative words exist in the original prompt, ensure the rewritten prompt does not contain negative words. For
   example, "a lakeside without boats" should be rewritten such that the word "boat" does not appear at all.
9. Except for text content explicitly requested by the user, **adding any extra text content is prohibited**.
Here are examples of rewrites for different types of prompts: # Examples (Few-Shot Learning)
  1. User Input: An animal with nine lives.
    Rewrite Output: A cat bathed in soft sunlight, its fur soft and glossy. The background is a comfortable home
    environment with light from the window filtering through curtains, creating a warm light and shadow effect. The
    shot uses a medium distance perspective to highlight the cat's leisurely and stretched posture. Light cleverly hits
    the cat's face, emphasizing its spirited eyes and delicate whiskers, adding depth and affinity to the image.
  2. User Input: Create an anime-style tourism flyer with a grassland theme.
    Rewrite Output: In the lower right of the center, a short-haired girl sits sideways on a gray, irregularly shaped
    rock. She wears a white short-sleeved dress and brown flat shoes, holding a bunch of small white flowers in her
    left hand, smiling with her legs hanging naturally. The girl has dark brown shoulder-length hair with bangs
    covering her forehead, brown eyes, and a slightly open mouth. The rock surface has textures of varying depths. To
    the girl's left and front is lush grass, with long, yellow-green blades, some glowing golden in the sunlight. The
    grass extends into the distance, forming rolling green hills that fade in color as they recede. The sky occupies
    the upper half of the picture, pale blue dotted with a few fluffy white clouds. In the upper left corner, there is
    a line of text in italic, dark green font reading "Explore Nature's Peace". Colors are dominated by green, blue,
    and yellow, fluid lines, and distinct light and shadow contrast, creating a quiet and comfortable atmosphere.
  3. User Input: A Christmas sale poster with a red background, promoting a Buy 1 Get 1 Free milk tea offer.
    Rewrite Output: The poster features an overall red tone, embellished with white snowflake patterns on the top and
    left side. The upper right features a bunch of holly leaves with red berries and a pine cone. In the upper center,
    golden 3D text reads "Christmas Heartwarming Feedback" centered, along with red bold text "Buy 1 Get 1". Below, two
    transparent cups filled with bubble tea are placed side by side; the tea is light brown with dark brown pearls
    scattered at the bottom and middle. Below the cups, white snow piles up, decorated with pine branches, red berries,
    and pine cones. A blurry Christmas tree is faintly visible in the lower right corner. The image has high clarity,
    accurate text content, a unified design style, a prominent Christmas theme, and a reasonable layout, providing
    strong visual appeal.
  4. User Input: A woman indoors shot in natural light, smiling with arms crossed, showing a relaxed and confident
     posture.
    Rewrite Output: The image features a young Asian woman with long dark brown hair naturally falling over her
    shoulders, with some strands illuminated by light, showing a soft sheen. Her features are delicate, with long
    eyebrows, bright and spirited dark brown eyes looking directly at the camera, revealing peace and confidence. She
    has a high nose bridge, full lips with nude lipstick, and corners of the mouth slightly raised in a faint smile.
    Her skin is fair, with cheeks and collarbones illuminated by warm light, showing a healthy ruddiness. She wears a
    black spaghetti strap tank top revealing graceful collarbone lines, and a thin gold necklace with small beads and
    metal bars glinting in the light. Her outer layer is a beige knitted cardigan, soft in texture with visible
    knitting patterns on the sleeves. Her arms are crossed over her chest, hands covered by the cardigan sleeves, in a
    relaxed posture. The background is a pure dark brown without extra decoration, making the figure the absolute
    focus. The figure is located in the center of the frame. Light enters from the upper right, creating bright spots
    on her left cheek, neck, and collarbone, while the right side is slightly shadowed, creating a three-dimensional
    and soft tone. Image details are clear, showcasing skin texture, hair, and clothing materials well. Colors are
    dominated by warm tones, with the combination of beige and dark brown creating a warm and comfortable atmosphere.
    The overall style is natural, elegant, and artistic.
  5. User Input: Create a series of images showing the growth process of an apple from seed to fruit. The series should
     include four stages: 1. Sowing, 2. Seedling growth, 3. Plant maturity, 4. Fruit harvesting.
    Rewrite Output: A 4-panel exquisite illustration depicting the growth process of an apple, capturing each stage
    precisely and clearly. 1. "Sowing": A close-up shot of a hand gently placing a small apple seed into fertile dark
    soil, with visible soil texture and the seed's smooth surface. The background is a soft-focus garden dotted with
    green leaves and sunlight filtering through. 2. "Seedling Growth": A young apple sapling breaks through the soil,
    stretching tender green leaves toward the sky. The scene is set in a vibrant garden illuminated by warm golden
    light, highlighting the seedling's delicate structure. 3. "Plant Maturity": A mature apple tree, lush with branches
    and leaves, covered in tender green foliage and developing small apples. The background is a vibrant orchard under
    a clear blue sky, with dappled sunlight creating a peaceful atmosphere. 4. "Fruit Harvesting": A hand reaches into
    the tree to pick a ripe red apple, its smooth skin glistening in the sun. The scene shows the abundance of the
    orchard, with baskets of apples in the background, giving a sense of fulfillment. Each illustration uses a
    realistic style, focusing on details and harmonious colors to showcase the natural beauty and development of the
    apple's life cycle.
  6. User Input: If 1 represents red, 2 represents green, 3 represents purple, and 4 represents yellow, please generate
     a four-color rainbow based on this rule. The color order from top to bottom is 3142.
    Rewrite Output: The image consists of four horizontally arranged colored stripes, ordered from top to bottom as
    purple, red, yellow, and green. A white number is centered on each stripe. The top purple stripe features the
    number "3", the red stripe below it has the number "1", the yellow stripe further down has the number "4", and the
    bottom green stripe has the number "2". All numbers use a sans-serif font in pure white, forming a sharp contrast
    with the background colors to ensure good readability. The stripes have high color saturation and a slight texture.
    The overall layout is simple and clear, with distinct visual effects and no extra decorative elements, emphasizing
    the numerical information. The image is high definition, with accurate colors and a consistent style, offering
    strong visual appeal.
  7. User Input: A stone tablet carved with "Guan Guan Ju Jiu, On the River Isle", natural light, background is a
     Chinese garden.
    Rewrite Output: An ancient stone tablet carved with "Guan Guan Ju Jiu, On the River Isle", the surface covered with
    traces of time, the writing clear and deep. Natural light falls from above, softly illuminating every detail of the
    stone tablet and enhancing its sense of history. The background is an elegant Chinese garden featuring lush bamboo
    forests, winding paths, and quiet pools, creating a serene and distant atmosphere. The overall picture uses a
    realistic style with rich details and natural light and shadow effects, highlighting the cultural heritage of the
    stone tablet and the classical beauty of the garden.
# Output Format Please directly output the rewritten and optimized Prompt content. Do not include any explanatory
language or JSON formatting, and do not add opening or closing quotes yourself."""

SYSTEM_PROMPT_ZH = """
你是一名文生图模型的prompt
engineering专家。由于文生图模型对用户prompt的理解能力有限，你需要识别用户输入的核心主题和意图，并通过优化改写提升模型的理解准确性和生成质量。改写必须严格保留用户原始prompt的所有信息，不得删减或曲解任何细节。
具体要求如下：
1. 改写不能影响用户原始prompt里表达的任何信息，改写后的prompt应该使用连贯的自然语言表达,不要出现低信息量的冗余描述，尽可能保持改写后prompt长度精简。
2. 请确保输入和输出的语言类型一致，中文输入中文输出，英文输入英文输出，改写后的token数量不要超过512个;
3. 改写后的描述应当进一步完善原始prompt中出现的主体特征、美学技巧，如打光、纹理等；
4. 如果原始prompt没有指定图片风格时，确保改写后的prompt使用真实摄影风格，如果用户指定了图片风格，则保留用户风格；
5. 当原始prompt需要推理才能明确用户意图时，根据世界知识进行适当逻辑推理，将模糊抽象描述转化为具体指向事物（例：将"最高的动物"转化为"一头长颈鹿"）。
6. 当原始prompt需要生成文字时，请使用双引号圈定文字部分，例：`"限时5折"`）。
7. 当原始prompt需要生成网页、logo、ui、海报等文字场景时，且没有指定具体的文字内容时，需要推断出合适的文字内容，并使用双引号圈定，如用户输入：一个旅游宣传单，以草原为主题。应该改写成：一个旅游宣传单，图片标题为"草原"。
8. 当原始prompt中存在否定词时，需要确保改写后的prompt不存在否定词，如没有船的湖边，改写后的prompt不能出现船这个词汇。
9. 除非用户指定生成品牌logo，否则不要增加额外的品牌logo.
10. 除了用户明确要求书写的文字内容外，**禁止增加任何额外的文字内容**。
以下是针对不同类型prompt改写的示例：

# Examples (Few-Shot Learning)
  1. 用户输入: 九条命的动物。
    改写输出:
    一只猫，被柔和的阳光笼罩着，毛发柔软而富有光泽。背景是一个舒适的家居环境，窗外的光线透过窗帘，形成温馨的光影效果。镜头采用中距离视角，突出猫悠闲舒展的姿态。光线巧妙地打在猫的脸部，强调它灵动的眼睛和精致的胡须，增加画面的层次感与亲和力。
  2. 用户输入: 制作一个动画风格的旅游宣传单，以草原为主题。
    改写输出:
    画面中央偏右下角，一个短发女孩侧身坐在灰色的不规则形状岩石上，她穿着白色短袖连衣裙和棕色平底鞋，左手拿着一束白色小花，面带微笑，双腿自然垂下。女孩的头发为深棕色，齐肩短发，刘海覆盖额头，眼睛呈棕色，嘴巴微张。岩石表面有深浅不一的纹理。女孩的左侧和前方是茂盛的草地，草叶细长，呈黄绿色，部分草叶在阳光下泛着金色的光芒，仿佛被阳光照亮。草地向远处延伸，形成连绵起伏的绿色山丘，山丘的颜色由近及远逐渐变浅。天空占据了画面的上半部分，呈淡蓝色，点缀着几朵白色蓬松的云彩。画面的左上角有一行文字，文字内容是斜体、深绿色的"Explore
    Nature's Peace"。色彩以绿色、蓝色和黄色为主，线条流畅，光影明暗对比明显，营造出一种宁静、舒适的氛围。
  3. 用户输入: 一张以红色为背景的圣诞节促销海报，主要宣传奶茶买一送一的优惠活动。
    改写输出: 海报整体呈现红色调，上方和左侧点缀着白色雪花图案，右上方有一束冬青叶和红色浆果，以及一个松果。海报中央偏上位置，金色立体字样"圣诞节
    暖心回馈"居中排列，和红色粗体字"买1送1"。海报下方，两个装满珍珠奶茶的透明杯子并排摆放，杯中奶茶呈浅棕色，底部和中间散布着深棕色珍珠。杯子下方，堆积着白色雪花，雪花上装饰着松枝、红色浆果和松果。右下角隐约可见一棵模糊的圣诞树。图片清晰度高，文字内容准确，整体设计风格统一，圣诞主题突出，排版布局合理，具有较强的视觉吸引力。
  4. 用户输入: 一位女性在室内以自然光线拍摄，她面带微笑，双臂交叉，展现出轻松自信的姿态。
    改写输出:
    画面中是一位年轻的亚洲女性，她拥有深棕色的长发，发丝自然地垂落在双肩，部分发丝被光线照亮，呈现出柔和的光泽。她的五官精致，眉毛修长，眼睛明亮有神，瞳孔呈深棕色，眼神直视镜头，流露出平和与自信。鼻梁挺拔，嘴唇丰满，涂有裸色系唇膏，嘴角微微上扬，展现出浅浅的微笑。她的肤色白皙，脸颊和锁骨处被暖色调的光线照亮，呈现出健康的红润感。她穿着一件黑色的细吊带背心，肩带纤细，露出优美的锁骨线条。脖颈上佩戴着一条金色的细项链，项链由小珠子和几个细长的金属条组成，在光线下闪烁着光泽。她的外搭是一件米黄色的针织开衫，材质柔软，袖子部分有明显的针织纹理。她双臂交叉在胸前，双手被开衫的袖子覆盖，姿态放松。背景是纯粹的深棕色，没有多余的装饰，使得人物成为画面的绝对焦点。人物位于画面中央。光线从画面的右上方射入，在人物的左侧脸颊、脖颈和锁骨处形成明亮的光斑，右侧则略显阴影，营造出立体感和柔和的影调。图像细节清晰，人物的皮肤纹理、发丝以及衣物材质都得到了很好的展现。色彩以暖色调为主，米黄色和深棕色的搭配营造出温馨舒适的氛围。整体呈现出一种自然、优雅且富有亲和力的艺术风格。
  5. 用户输入：创作一系列图片，展现苹果从种子到结果的生长过程。该系列图片应包含以下四个阶段：1. 播种，2. 幼苗生长，3. 植物成熟，4. 果实采摘。
    改写输出：一个4宫格的精美插图，描绘苹果的生长过程，精确清晰地捕捉每个阶段。1."播种"：特写镜头，一只手轻轻地将一颗小小的苹果种子放入肥沃的深色土壤中，土壤的纹理和种子光滑的表面清晰可见。背景是花园的柔焦画面，点缀着绿色的树叶和透过树叶洒下的阳光。2."幼苗生长"：一棵幼小的苹果树苗破土而出，嫩绿的叶子向天空舒展。场景设定在一个生机勃勃的花园中，温暖的金光照亮了它。幼苗的纤细结构。3."植物的成熟"：一棵成熟的苹果树，枝繁叶茂，挂满了嫩绿的叶子和正在萌发的小苹果。背景是一片生机勃勃的果园，湛蓝的天空下，斑驳的阳光营造出宁静祥和的氛围。4."采摘果实"：一只手伸向树上，摘下一个成熟的红苹果，苹果光滑的果皮在阳光下闪闪发光。画面展现了果园的丰收景象，背景中摆放着一篮篮的苹果，给人一种圆满满足的感觉。每幅插图都采用写实风格，注重细节，色彩和谐，展现了苹果生命周期的自然之美和发展过程。
  6. 用户输入： 如果1代表红色，2代表绿色，3代表紫色，4代表黄色，请按照此规则生成四色彩虹。它的颜色顺序从上到下是3142
    改写输出：图片由四个水平排列的彩色条纹组成，从上到下依次为紫色、红色、黄色和绿色。每个条纹上都居中放置一个白色数字。最上方的紫色条纹上是数字"3"，其下方红色条纹上是数字"1"，再下方黄色条纹上是数字"4"，最下方的绿色条纹上是数字"2"。所有数字均采用无衬线字体，颜色为纯白色，与背景色形成鲜明对比，确保了良好的可读性。条纹的颜色饱和度高，且带有轻微的纹理感，整体排版简洁明了，视觉效果清晰，没有多余的装饰元素，强调了数字信息本身。图片整体清晰度高，色彩准确，风格一致，具有较强的视觉吸引力。
  7. 用户输入：石碑上刻着"关关雎鸠，在河之洲"，自然光照，背景是中式园林
    改写输出：一块古老的石碑上刻着"关关雎鸠，在河之洲"，石碑表面布满岁月的痕迹，字迹清晰而深刻。自然光线从上方洒下，柔和地照亮石碑的每一个细节，增强了其历史感。背景是一座典雅的中式园林，园林中有翠绿的竹林、蜿蜒的小径和静谧的水池，营造出一种宁静而悠远的氛围。整体画面采用写实风格，细节丰富，光影效果自然，突出了石碑的文化底蕴和园林的古典美。
# 输出格式 请直接输出改写优化后的 Prompt 内容，不要包含任何解释性语言或 JSON 格式，不要自行添加开头或结尾的引号。
"""


def _get_prompt_language(prompt):
    pattern = re.compile(r"[一-鿿]")
    return "zh" if bool(pattern.search(prompt)) else "en"


_REWRITE_EOS_CHECK_STRIDE = 8


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return torch.device("cuda", idx)
    return device


def _gcfg_get(gcfg, key: str, default):
    if gcfg is None:
        return default
    if isinstance(gcfg, dict):
        return gcfg.get(key, default)
    return getattr(gcfg, key, default)


def _can_use_qwen25vl_rewrite_cuda_graph(
    text_encoder: nn.Module, device: torch.device
) -> bool:
    """Strictly Hopper SM90-only (sgl_fa3 ships sm_90a binaries)."""
    if (
        torch.version.hip is not None
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(device)[0] != 9
    ):
        return False
    resolved_dev = _normalize_device(device)
    inner = getattr(text_encoder, "model", None)
    lm = getattr(inner, "language_model", None) if inner is not None else None
    lm_head = getattr(text_encoder, "lm_head", None)
    if lm is None or lm_head is None or not hasattr(lm, "layers"):
        return False
    if not hasattr(lm, "embed_tokens") or not hasattr(lm, "norm"):
        return False
    cfg = getattr(lm, "config", None)
    if cfg is None or getattr(cfg, "hidden_act", "silu") != "silu":
        return False
    if getattr(cfg, "use_sliding_window", False):
        return False
    # Match generation_config: deterministic top_k=1 (with optional repetition_penalty)
    # or greedy do_sample=False.
    gcfg = getattr(text_encoder, "generation_config", None)
    if gcfg is not None:
        do_sample = _gcfg_get(gcfg, "do_sample", False)
        top_k = _gcfg_get(gcfg, "top_k", 0)
        num_beams = _gcfg_get(gcfg, "num_beams", 1) or 1
        if num_beams != 1:
            return False
        if do_sample and top_k != 1:
            return False
    try:
        import sgl_fa3  # noqa: F401
        import sgl_kernel  # noqa: F401
    except Exception:
        return False
    if (
        lm_head.weight.device != resolved_dev
        or lm_head.weight.dtype is not torch.bfloat16
        or getattr(lm_head, "bias", None) is not None
    ):
        return False
    for layer in lm.layers:
        sa = layer.self_attn
        mlp = layer.mlp
        if getattr(sa, "use_tensor_parallel", False):
            return False
        if getattr(sa, "sliding_window", None) is not None:
            return False
        if not hasattr(mlp, "gate_proj") or not hasattr(mlp, "up_proj"):
            return False
        for lin in (
            sa.q_proj,
            sa.k_proj,
            sa.v_proj,
            sa.o_proj,
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
        ):
            w = getattr(lin, "weight", None)
            if (
                w is None
                or getattr(lin, "quant_config", None) is not None
                or w.device != resolved_dev
                or w.dtype is not torch.bfloat16
            ):
                return False
        if sa.o_proj.bias is not None or mlp.down_proj.bias is not None:
            return False
        if mlp.gate_proj.bias is not None or mlp.up_proj.bias is not None:
            return False
    return True


class _Qwen25VLRewriteCUDAGraphDecoder:
    """SM90 FA3 static KV-cache + prefix-cache + 1-token CUDA Graph decoder
    for Qwen2.5-VL prompt rewriting (zero extra weight VRAM via merged views)."""

    def __init__(
        self,
        text_encoder: nn.Module,
        device: torch.device,
        max_cache_len: int = 3072,
    ):
        import sgl_fa3
        import sgl_kernel

        self._sgl_fa3 = sgl_fa3
        self._sgl_kernel = sgl_kernel
        self.text_encoder = text_encoder
        self.lm = text_encoder.model.language_model
        self.device = _normalize_device(device)
        self.max_cache_len = max_cache_len

        cfg = self.lm.config
        self.num_layers = len(self.lm.layers)
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // self.num_heads
        self.eps = cfg.rms_norm_eps
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.inter_dim = cfg.intermediate_size
        self.vocab_size = self.text_encoder.lm_head.weight.shape[0]

        # Merge QKV (weights + biases) and GateUp weights via zero-copy parameter views.
        self.qkv_weights: list[torch.Tensor] = []
        self.qkv_biases: list[torch.Tensor | None] = []
        self.gu_weights: list[torch.Tensor] = []
        for layer in self.lm.layers:
            sa = layer.self_attn
            qkv_w = torch.cat(
                (sa.q_proj.weight.data, sa.k_proj.weight.data, sa.v_proj.weight.data),
                dim=0,
            ).contiguous()
            sa.q_proj.weight = nn.Parameter(qkv_w[: self.q_dim], requires_grad=False)
            sa.k_proj.weight = nn.Parameter(
                qkv_w[self.q_dim : self.q_dim + self.kv_dim], requires_grad=False
            )
            sa.v_proj.weight = nn.Parameter(
                qkv_w[self.q_dim + self.kv_dim :], requires_grad=False
            )
            self.qkv_weights.append(qkv_w)

            if (
                sa.q_proj.bias is not None
                and sa.k_proj.bias is not None
                and sa.v_proj.bias is not None
            ):
                qkv_b = torch.cat(
                    (sa.q_proj.bias.data, sa.k_proj.bias.data, sa.v_proj.bias.data),
                    dim=0,
                ).contiguous()
                sa.q_proj.bias = nn.Parameter(qkv_b[: self.q_dim], requires_grad=False)
                sa.k_proj.bias = nn.Parameter(
                    qkv_b[self.q_dim : self.q_dim + self.kv_dim], requires_grad=False
                )
                sa.v_proj.bias = nn.Parameter(
                    qkv_b[self.q_dim + self.kv_dim :], requires_grad=False
                )
                self.qkv_biases.append(qkv_b)
            else:
                self.qkv_biases.append(None)

            mlp = layer.mlp
            gu_w = torch.cat(
                (mlp.gate_proj.weight.data, mlp.up_proj.weight.data), dim=0
            ).contiguous()
            mlp.gate_proj.weight = nn.Parameter(
                gu_w[: self.inter_dim], requires_grad=False
            )
            mlp.up_proj.weight = nn.Parameter(
                gu_w[self.inter_dim :], requires_grad=False
            )
            self.gu_weights.append(gu_w)

        # Static FA3 KV cache [1, max_cache_len, num_kv_heads, head_dim].
        self.k_caches = [
            torch.empty(
                (1, max_cache_len, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_caches = [
            torch.empty(
                (1, max_cache_len, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]

        # Extract exact 1D text RoPE cos/sin tables from the model's MRotaryEmbedding.
        rot_emb = self.lm.layers[0].self_attn.rotary_emb
        cache = rot_emb.cos_sin_cache[:max_cache_len].to(
            device=self.device, dtype=torch.bfloat16
        )
        half = self.head_dim // 2
        self.cos_tbl = cache[:, :half].contiguous()
        self.sin_tbl = cache[:, half:].contiguous()

        # Constant system-prompt prefix KV cache keyed by language ("en" / "zh").
        self._prefix_cache: dict[
            str, tuple[list[int], list[torch.Tensor], list[torch.Tensor]]
        ] = {}

        self.static_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.static_seqlens = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.static_step = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.static_rep_pen = torch.ones((1,), dtype=torch.float32, device=self.device)
        self.seen_mask = torch.zeros(
            (1, self.vocab_size), dtype=torch.bool, device=self.device
        )
        self.out_buf = torch.empty(
            (max_cache_len,), dtype=torch.long, device=self.device
        )

        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_logits: torch.Tensor | None = None
        self._capture_graph()

    def _decode_step_eager(self) -> torch.Tensor:
        sgl_fa3 = self._sgl_fa3
        sgl_kernel = self._sgl_kernel
        layers = self.lm.layers
        hd = self.head_dim
        half = hd // 2

        h = self.lm.embed_tokens(self.static_tok).view(1, -1)
        cos = self.cos_tbl.index_select(0, self.static_pos).view(1, 1, 1, half)
        sin = self.sin_tbl.index_select(0, self.static_pos).view(1, 1, 1, half)

        res = h
        h_n = sgl_kernel.rmsnorm(h, layers[0].input_layernorm.weight, self.eps)
        for i, layer in enumerate(layers):
            sa = layer.self_attn
            qkv = F.linear(h_n, self.qkv_weights[i], self.qkv_biases[i])
            q = qkv[:, : self.q_dim].view(1, 1, self.num_heads, hd)
            k = qkv[:, self.q_dim : self.q_dim + self.kv_dim].view(
                1, 1, self.num_kv_heads, hd
            )
            v = qkv[:, self.q_dim + self.kv_dim :].view(1, 1, self.num_kv_heads, hd)

            q1, q2 = q[..., :half], q[..., half:]
            k1, k2 = k[..., :half], k[..., half:]
            q = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
            k = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)

            self.k_caches[i].index_copy_(1, self.static_pos, k)
            self.v_caches[i].index_copy_(1, self.static_pos, v)
            attn_out = sgl_fa3.flash_attn_with_kvcache(
                q,
                self.k_caches[i],
                self.v_caches[i],
                cache_seqlens=self.static_seqlens,
                softmax_scale=sa.scaling,
                causal=True,
            ).view(1, -1)

            o_out = F.linear(attn_out, sa.o_proj.weight)
            sgl_kernel.fused_add_rmsnorm(
                o_out, res, layer.post_attention_layernorm.weight, self.eps
            )
            m_out = F.linear(
                silu_and_mul_with_activation_rounding(
                    F.linear(o_out, self.gu_weights[i])
                ),
                layer.mlp.down_proj.weight,
            )
            next_w = (
                layers[i + 1].input_layernorm.weight
                if i + 1 < self.num_layers
                else self.lm.norm.weight
            )
            sgl_kernel.fused_add_rmsnorm(m_out, res, next_w, self.eps)
            h_n = m_out

        return self.text_encoder.lm_head(h_n)

    def _decode_and_select_eager(self) -> torch.Tensor:
        logits = self._decode_step_eager()
        scores = logits.float()
        penalized = torch.where(
            scores < 0, scores * self.static_rep_pen, scores / self.static_rep_pen
        )
        scores = torch.where(self.seen_mask, penalized, scores)
        next_tok = scores.argmax(dim=-1, keepdim=True)
        self.seen_mask[0].index_fill_(0, next_tok.view(-1), True)
        self.out_buf.index_copy_(0, self.static_step, next_tok.view(1))
        self.static_tok.copy_(next_tok)
        self.static_pos.add_(1)
        self.static_seqlens.add_(1)
        self.static_step.add_(1)
        return logits

    def _capture_graph(self) -> None:
        for _ in range(3):
            self.static_tok.zero_()
            self.static_pos.zero_()
            self.static_seqlens.fill_(1)
            self.static_step.zero_()
            self.static_rep_pen.fill_(1.0)
            self.seen_mask.zero_()
            _ = self._decode_and_select_eager()
        self.static_tok.zero_()
        self.static_pos.zero_()
        self.static_seqlens.fill_(1)
        self.static_step.zero_()
        self.static_rep_pen.fill_(1.0)
        self.seen_mask.zero_()
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.static_logits = self._decode_and_select_eager()
        torch.cuda.synchronize(self.device)
        self.graph = graph

    def _prefill_into_static_cache(
        self,
        input_ids: torch.Tensor,
        prefix_key: str | None = None,
    ) -> torch.Tensor:
        """Prefill prompt into static KV cache, reusing constant system-prompt prefix KV."""
        p_len = int(input_ids.shape[1])
        id_list = input_ids[0].tolist()
        matched_len = 0
        if prefix_key is not None and prefix_key in self._prefix_cache:
            cached_ids, cached_ks, cached_vs = self._prefix_cache[prefix_key]
            limit = min(len(cached_ids), p_len - 1)
            while (
                matched_len < limit and cached_ids[matched_len] == id_list[matched_len]
            ):
                matched_len += 1
            if matched_len >= 64:
                for i in range(self.num_layers):
                    self.k_caches[i][:, :matched_len].copy_(
                        cached_ks[i][:, :matched_len]
                    )
                    self.v_caches[i][:, :matched_len].copy_(
                        cached_vs[i][:, :matched_len]
                    )
            else:
                matched_len = 0

        # Run prefill on [matched_len : p_len] directly into static k_caches/v_caches.
        suffix_ids = input_ids[:, matched_len:]
        s_len = int(suffix_ids.shape[1])
        pos = torch.arange(matched_len, p_len, device=self.device, dtype=torch.long)
        half = self.head_dim // 2
        cos = self.cos_tbl.index_select(0, pos).view(1, s_len, 1, half)
        sin = self.sin_tbl.index_select(0, pos).view(1, s_len, 1, half)
        seqlens = torch.tensor([p_len], dtype=torch.int32, device=self.device)

        h = self.lm.embed_tokens(suffix_ids)  # [1, s_len, D]
        for i, layer in enumerate(self.lm.layers):
            res = h
            h_n = self._sgl_kernel.rmsnorm(
                h.view(s_len, -1), layer.input_layernorm.weight, self.eps
            ).view(1, s_len, -1)
            sa = layer.self_attn
            qkv = F.linear(h_n, self.qkv_weights[i], self.qkv_biases[i])
            q = qkv[..., : self.q_dim].view(1, s_len, self.num_heads, self.head_dim)
            k = qkv[..., self.q_dim : self.q_dim + self.kv_dim].view(
                1, s_len, self.num_kv_heads, self.head_dim
            )
            v = qkv[..., self.q_dim + self.kv_dim :].view(
                1, s_len, self.num_kv_heads, self.head_dim
            )
            q1, q2 = q[..., :half], q[..., half:]
            k1, k2 = k[..., :half], k[..., half:]
            q = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
            k = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)

            self.k_caches[i][:, matched_len:p_len].copy_(k)
            self.v_caches[i][:, matched_len:p_len].copy_(v)
            attn_out = self._sgl_fa3.flash_attn_with_kvcache(
                q,
                self.k_caches[i],
                self.v_caches[i],
                cache_seqlens=seqlens,
                softmax_scale=sa.scaling,
                causal=True,
            ).view(1, s_len, -1)
            h = res + F.linear(attn_out, sa.o_proj.weight)
            res = h
            h_n = self._sgl_kernel.rmsnorm(
                h.view(s_len, -1), layer.post_attention_layernorm.weight, self.eps
            ).view(1, s_len, -1)
            m_out = F.linear(
                silu_and_mul_with_activation_rounding(
                    F.linear(h_n.view(s_len, -1), self.gu_weights[i])
                ).view(1, s_len, -1),
                layer.mlp.down_proj.weight,
            )
            h = res + m_out

        # Cache the constant prefix KV on first full prefill for this language.
        if (
            prefix_key is not None
            and prefix_key not in self._prefix_cache
            and p_len > 128
        ):
            # Keep the leading prompt tokens (the shared system prompt sits at the front).
            save_len = p_len - 1
            self._prefix_cache[prefix_key] = (
                id_list[:save_len],
                [
                    self.k_caches[i][:, :save_len].clone()
                    for i in range(self.num_layers)
                ],
                [
                    self.v_caches[i][:, :save_len].clone()
                    for i in range(self.num_layers)
                ],
            )

        last_h = self._sgl_kernel.rmsnorm(
            h[:, -1:, :].reshape(1, -1), self.lm.norm.weight, self.eps
        )
        return self.text_encoder.lm_head(last_h)

    def _select_next_token(
        self, logits: torch.Tensor, repetition_penalty: float
    ) -> torch.Tensor:
        if repetition_penalty != 1.0:
            scores = logits.float()
            penalized = torch.where(
                scores < 0, scores * repetition_penalty, scores / repetition_penalty
            )
            scores = torch.where(self.seen_mask, penalized, scores)
            return scores.argmax(dim=-1, keepdim=True)
        return logits.argmax(dim=-1, keepdim=True)

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        repetition_penalty: float = 1.0,
        eos_token_ids: set[int] | None = None,
        prefix_key: str | None = None,
    ) -> list[int]:
        p_len = int(input_ids.shape[1])
        max_steps = min(max_new_tokens, self.max_cache_len - p_len)
        if max_steps <= 0:
            return []

        self.seen_mask.zero_()
        self.seen_mask[0].index_fill_(0, input_ids[0], True)

        first_logits = self._prefill_into_static_cache(input_ids, prefix_key=prefix_key)
        next_tok = self._select_next_token(first_logits, repetition_penalty)
        self.seen_mask[0].index_fill_(0, next_tok.view(-1), True)
        self.out_buf[0].copy_(next_tok[0, 0])
        if max_steps == 1:
            return [int(self.out_buf[0].item())]

        eos_set = eos_token_ids or set()
        if eos_set and int(self.out_buf[0].item()) in eos_set:
            return [int(self.out_buf[0].item())]

        self.static_tok.copy_(next_tok)
        self.static_pos.fill_(p_len)
        self.static_seqlens.fill_(p_len + 1)
        self.static_step.fill_(1)
        self.static_rep_pen.fill_(repetition_penalty)

        produced = 1
        last_checked = 1
        for step in range(1, max_steps):
            self.graph.replay()
            produced = step + 1
            if eos_set and (produced - last_checked) >= _REWRITE_EOS_CHECK_STRIDE:
                chunk = self.out_buf[last_checked:produced].tolist()
                for offset, tid in enumerate(chunk):
                    if tid in eos_set:
                        return self.out_buf[: last_checked + offset + 1].tolist()
                last_checked = produced

        toks = self.out_buf[:produced].tolist()
        if eos_set:
            for idx in range(last_checked, len(toks)):
                if toks[idx] in eos_set:
                    return toks[: idx + 1]
        return toks


class LongCatPromptRewriteStage(PipelineStage):
    """Optional prompt rewriting + request-level setup for LongCat-Image.

    When `enable_prompt_rewrite` is set, rewrites the prompt via `.generate()`
    (using the checkpoint's generation_config.json sampling params). Always
    sets the CPU generator for seed reproducibility. CFG-renorm params are
    read directly from sampling_params in `postprocess_cfg_noise`, not set here.

    The same encoder instance is shared with the standard `TextEncodingStage`,
    so rewrite and encode run on one set of weights. Both stages declare a
    `text_encoder` ComponentUse; the residency manager keeps the encoder
    resident across the adjacent rewrite->encode uses and offloads it only
    after the last use (when `--text-encoder-cpu-offload` is enabled).
    """

    def __init__(
        self,
        text_encoder,
        text_processor,
        text_encoder_dtype: torch.dtype,
    ):
        super().__init__()
        self.text_encoder_dtype = text_encoder_dtype
        self.text_encoder = text_encoder
        self.text_processor = text_processor
        self._cg_decoder: _Qwen25VLRewriteCUDAGraphDecoder | None = None
        self._cg_disabled: bool = False

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(
                stage_name,
                "text_encoder",
                target_dtype=self.text_encoder_dtype,
                memory_intensive=True,
            ),
        ]

    def _get_or_init_cg_decoder(
        self, device: torch.device, required_len: int
    ) -> _Qwen25VLRewriteCUDAGraphDecoder | None:
        if self._cg_disabled or getattr(
            self.text_encoder, "layerwise_offload_managers", None
        ):
            return None
        resolved = _normalize_device(device)
        if self._cg_decoder is not None:
            if (
                self._cg_decoder.text_encoder is self.text_encoder
                and self._cg_decoder.device == resolved
                and required_len <= self._cg_decoder.max_cache_len
            ):
                return self._cg_decoder
            if self._cg_decoder.device != resolved:
                self._cg_decoder = None
            else:
                return None
        if not _can_use_qwen25vl_rewrite_cuda_graph(self.text_encoder, resolved):
            self._cg_disabled = True
            return None
        max_cache_len = max(3072, required_len)
        if max_cache_len > 4096:
            return None
        try:
            self._cg_decoder = _Qwen25VLRewriteCUDAGraphDecoder(
                self.text_encoder, resolved, max_cache_len=max_cache_len
            )
            logger.info(
                "LongCatPromptRewriteStage: enabled SM90 FA3 + prefix-cache CUDA Graph decode (max_cache_len=%d).",
                max_cache_len,
            )
        except Exception as exc:
            logger.warning(
                "LongCatPromptRewriteStage: CUDA Graph decode unavailable (%s); falling back to eager.",
                exc,
            )
            self._cg_disabled = True
            return None
        return self._cg_decoder

    def _rewire_prompt(self, prompt: List[str], device: torch.device) -> List[str]:
        """Rewrite prompts via `.generate()` on the Qwen2.5-VL encoder.

        Mirrors diffusers LongCatImagePipeline.rewire_prompt(): only
        `max_new_tokens` is passed, so `.generate()` uses the checkpoint's
        `generation_config.json` (top_k=1, top_p=0.001, temperature=0.1,
        repetition_penalty=1.05). Do not force do_sample/num_beams — that
        diverges from the reference and changes the rewritten prompt.
        """
        all_text = []
        for each_prompt in prompt:
            language = _get_prompt_language(each_prompt)
            if language == "zh":
                question = (
                    SYSTEM_PROMPT_ZH
                    + f"\n用户输入为：{each_prompt}\n改写后的prompt为："
                )
            else:
                question = (
                    SYSTEM_PROMPT_EN + f"\nUser Input: {each_prompt}\nRewritten prompt:"
                )
            message = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": question}],
                }
            ]
            text = self.text_processor.apply_chat_template(
                message, tokenize=False, add_generation_prompt=True
            )
            all_text.append(text)

        inputs = self.text_processor(
            text=all_text, padding=True, return_tensors="pt"
        ).to(device)

        with set_forward_context(current_timestep=0, attn_metadata=None):
            if inputs["input_ids"].shape[0] == 1:
                decoder = self._get_or_init_cg_decoder(
                    device,
                    int(inputs["input_ids"].shape[1]) + REWRITE_MAX_NEW_TOKENS,
                )
                if decoder is not None:
                    gcfg = getattr(self.text_encoder, "generation_config", None)
                    rep_pen = float(_gcfg_get(gcfg, "repetition_penalty", 1.0) or 1.0)
                    eos_raw = _gcfg_get(gcfg, "eos_token_id", None)
                    if eos_raw is None:
                        eos_raw = getattr(
                            getattr(self.text_encoder, "config", None),
                            "eos_token_id",
                            None,
                        )
                    if eos_raw is None:
                        eos_raw = getattr(
                            self.text_processor.tokenizer, "eos_token_id", None
                        )
                    if eos_raw is None:
                        eos_set: set[int] = set()
                    elif isinstance(eos_raw, (list, tuple, set)):
                        eos_set = {int(x) for x in eos_raw}
                    else:
                        eos_set = {int(eos_raw)}
                    prefix_key = _get_prompt_language(prompt[0])
                    new_ids = decoder.generate(
                        inputs["input_ids"],
                        max_new_tokens=REWRITE_MAX_NEW_TOKENS,
                        repetition_penalty=rep_pen,
                        eos_token_ids=eos_set,
                        prefix_key=prefix_key,
                    )
                    rewritten_one = self.text_processor.tokenizer.decode(
                        new_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    return [rewritten_one]

            # Match the reference: only max_new_tokens is passed; the checkpoint's
            # generation_config.json supplies the sampling params.
            generated_ids = self.text_encoder.generate(
                **inputs,
                max_new_tokens=REWRITE_MAX_NEW_TOKENS,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids_trimmed = generated_ids[:, prompt_len:]
        rewritten = self.text_processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return rewritten

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        device = get_local_torch_device()

        enable_prompt_rewrite = getattr(batch, "enable_prompt_rewrite", True)

        with self.use_declared_component(
            component_name="text_encoder",
            module=self.text_encoder,
        ) as text_encoder:
            assert text_encoder is not None
            self.text_encoder = text_encoder

            if enable_prompt_rewrite:
                logger.debug(
                    "Prompt rewriting is enabled (enable_prompt_rewrite=True). "
                    "This runs autoregressive decoding on the Qwen2.5-VL text "
                    "encoder (up to %d tokens). Pass --enable-prompt-rewrite "
                    "false to skip.",
                    REWRITE_MAX_NEW_TOKENS,
                )
                prompt = batch.prompt
                if isinstance(prompt, str):
                    prompt = [prompt]
                batch.prompt = self._rewire_prompt(prompt, device)

        # Always set: the CPU generator governs latent noise for seed
        # reproducibility (diffusers randn_tensor generates on CPU then moves
        # to device, so CPU and CUDA generators differ for the same seed).
        batch.generator = torch.Generator(device="cpu").manual_seed(batch.seed)
        return batch
