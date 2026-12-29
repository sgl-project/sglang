# FineART-VLA subtask decoding

Run the LeRobot FineART-VLA subtask checkpoint on one NVIDIA GPU with the
SGLang Diffusion dependencies. The example uses three synthetic camera images
and checks normalized actions without connecting to hardware.

## Start the action server

Use a local checkpoint directory named `fineart_vla_base` and a PaliGemma
tokenizer. If you already have the tokenizer, set `TOKENIZER` to its directory.
The commands below use the public Big Vision SentencePiece model with the
Gemma tokenizer class in Transformers 5.19.

```bash
hf download lerobot/fineart_vla_base --local-dir fineart_vla_base
TOKENIZER="$PWD/paligemma_tokenizer"
mkdir -p "$TOKENIZER"
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$TOKENIZER/tokenizer.model"
printf '%s\n' '{"tokenizer_class":"GemmaTokenizer","add_bos_token":true}' \
  > "$TOKENIZER/tokenizer_config.json"

python -m sglang.multimodal_gen.runtime.entrypoints.cli.main serve \
  --model-path "$PWD/fineart_vla_base" --fineart-tokenizer "$TOKENIZER" \
  --host 127.0.0.1 --port 30000 --num-gpus 1
```

In another terminal, run the client from the repository root.

```bash
python examples/usage/fineart_vla/check_actions.py
```

## Choose how the policy conditions actions

Set `input.observation.subtask_mode` on `POST /v1/actions/generations`.

| Mode | Behavior |
| --- | --- |
| `action` (default) | Treat `input.task` as the current subtask. Skip language generation. |
| `predict` | Predict a subtask from the task and images. Rebuild the low-level prompt with the subtask and normalized state, as in the checkpoint's two-stream recipe. |
| `joint` (experimental) | Condition actions on the exact original prompt and generated causal span, including EOS. Reuse the decoder KV directly. Use only for joint-sequence evaluation. This mode rejects a separate state vector. |

The last two modes return `extras.subtask` and `extras.subtask_tokens`.
Generation uses greedy decoding with a 128-token limit. The joint mode and
the two-stream recipe supply different inputs to the action expert. Comparing
their action values directly does not measure cache correctness.

Supply the checkpoint's normalized state and read normalized action values
from `data[0].action.values`. For the base checkpoint this is a 50 by 14
array. The client checks that replaying the generated subtask in action mode
with identical noise reproduces the predicted action chunk. The client must
apply its robot-specific normalization and action conversion outside the server.
