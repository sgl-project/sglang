#!/bin/bash
# make.sh DIR: the benchmark client's tokenizer for Amazon Ergo, in DIR.
#
# The checkpoint's tokenizer.json maps literal control text (such as "<ctrl0>" inside a prompt) to control ids, so a
# client that loads it counts and builds prompts differently from the server. This directory loads the checkpoint's
# SentencePiece model through tokenization_ergo.py instead: the same encode / decode as SGLang's ErgoTokenizer.
# It holds the checkpoint's tokenizer.model, chat_template.jinja and generation_config.json, its tokenizer_config.json
# with an auto_map entry added, and tokenization_ergo.py; tokenizer.json is left out on purpose.
# Needs huggingface_hub (the hf command); load it with trust_remote_code=True.
set -euo pipefail

D=${1:?usage: make.sh DIR}
REV=5700ec7df58ec686f71aff5705e640c03aa530f9
mkdir -p "$D"
hf download Amazon-FMR/Ergo tokenizer.model tokenizer_config.json chat_template.jinja generation_config.json \
  --revision "$REV" --local-dir "$D"
cp "$(dirname "$0")/tokenization_ergo.py" "$D/"
python3 - "$D/tokenizer_config.json" <<'EOF'
import json, sys
with open(sys.argv[1]) as f:
    config = json.load(f)
config["auto_map"] = {"AutoTokenizer": ["tokenization_ergo.ErgoTokenizer", None]}
with open(sys.argv[1], "w") as f:
    json.dump(config, f, indent=2)
EOF
cd "$D" && sha256sum -c - <<'EOF'
e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a  chat_template.jinja
b769a629ffad9bd136f50c70322ab3fa97c965d7d24712db7abc784e56db6356  generation_config.json
128db4e5799e3a7069e860d682da10fb7d161fc1c5102d02d9a1f525bd2101ab  tokenization_ergo.py
8146667a1240dd1078cb744fed064230b0d86fdfeda5321d749cb9109a9e5431  tokenizer.model
d976949598fc5e5a5b68f3c7832b839ca2735e65164b2e93a1d13ea9cce2ba12  tokenizer_config.json
EOF
