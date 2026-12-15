# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""VILA image processor.

VILA uses the LLaVA image path with ``image_aspect_ratio="resize"`` (a plain
square resize, not anyres), so the shared LlavaImageProcessor is reused with
the VILA model class registered against it.
"""

from sglang.srt.models.vila import LlavaLlamaModel
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor


class VILAImageProcessor(LlavaImageProcessor):
    models = [LlavaLlamaModel]
