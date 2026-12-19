---
title: "Web Search and Fetch"
metatags:
    description: "Built-in server-side web_search and web_fetch tools in SGLang for tool-calling models."
---

SGLang can run **`web_search`** and **`web_fetch`** on the server, so a model can search the web and read page contents during a request without a tool-execution loop in your client.

Native web search is opt-in. Select a provider with `SGLANG_WEB_SEARCH_PROVIDER=epochal` or `SGLANG_WEB_SEARCH_PROVIDER=exa`, or set a vendor key (`EPOCHAL_API_KEY`, `EXA_API_KEY`) and SGLang selects that provider for you. With no provider and no key, a request that asks for web search is rejected and no query leaves the server. [Epochal](https://epochal.com) serves a keyless free tier that is shared and rate-limited per IP; `EPOCHAL_API_KEY` ([console.epochal.com/keys](https://console.epochal.com/keys)) raises those limits.

## Launch server

Set `--tool-call-parser` to match your model (see [Tool Parser](/docs/advanced_features/tool_parser)):

```bash
export SGLANG_WEB_SEARCH_PROVIDER=epochal
# Optional: set EPOCHAL_API_KEY for higher rate limits
# export EPOCHAL_API_KEY=YOUR_EPOCHAL_KEY

python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --tool-call-parser qwen \
  --port 30000
```

When a request enables web search, SGLang adds `web_search` and `web_fetch` tool definitions to it (renaming them if the request already declares a tool by that name), runs the calls the model makes concurrently on the server across turns, and returns the final grounded answer. The built-in calls never reach your client.

## Chat Completions (`/v1/chat/completions`)

Pass `web_search_options` in the request body (via `extra_body` in the OpenAI Python SDK). A non-streaming response carries a `url_citation` entry in `message.annotations` for every source URL the answer spells out, with the `start_index` / `end_index` of that URL in `message.content`; a source the answer never names has no span to point at and is not reported. Streaming responses forward text and reasoning deltas while suppressing the server's own search and fetch calls.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="None")

response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[
        {"role": "user", "content": "What are the main highlights of SGLang v1.0?"}
    ],
    extra_body={
        "web_search_options": {
            "search_context_size": "medium",  # "low" (5), "medium" (10), "high" (20)
            "allowed_domains": ["lmsys.org", "docs.sglang.io"],
            "user_location": {
                "type": "approximate",
                "approximate": {"country": "US"},
            },
        }
    },
)

print(response.choices[0].message.content)
print(response.choices[0].message.annotations)
```

`web_search_options` fields:
- `search_context_size`: `"low"` (5 results), `"medium"` (10 results), or `"high"` (20 results).
- `allowed_domains` / `blocked_domains` *(SGLang extension)*: domain allowlist and blocklist, enforced on search results and on page fetches, including the URL a fetch redirects to.
- `user_location`: geographic hint, for example `{"type": "approximate", "approximate": {"country": "US"}}`.

## Responses API (`/v1/responses`)

Pass `web_search`, `web_search_preview`, or `web_fetch` in `tools`. This works on GPT-OSS (Harmony) and on any tool-calling model configured with `--tool-call-parser`, streaming or not. A response carries `web_search_call` output items (`search` / `open_page`) and, when streaming, `response.web_search_call.{in_progress,searching,completed}` events; the server's own tool calls never reach the client.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="None")

response = client.responses.create(
    model="Qwen/Qwen3-8B",
    input="Find the latest SGLang release notes and summarize the highlights.",
    tools=[
        {
            "type": "web_search",
            "filters": {"allowed_domains": ["github.com", "lmsys.org"]},
            "search_context_size": "medium",
        }
    ],
)

print(response.output_text)
```

`max_tool_calls` caps the server-side calls one request may spend; `0` allows none, and on non-GPT-OSS models it only lowers the `SGLANG_WEB_SEARCH_MAX_CALLS` default, which GPT-OSS's own browser tool does not take. Declare `{"type": "web_fetch"}` *(SGLang extension, non-GPT-OSS models)* alone to allow page fetching without web search, optionally with its own `filters`; a fetch that `web_search` offers alongside its results takes `web_search`'s filters instead.

## Configuration

| Environment variable | Default | Description |
| --- | --- | --- |
| `SGLANG_WEB_SEARCH_PROVIDER` | unset (disabled) | `epochal` or `exa`; `none` (or `off` / `disabled`) keeps web search off even when a vendor key is set. |
| `EPOCHAL_API_KEY` | unset | Epochal API key ([console.epochal.com/keys](https://console.epochal.com/keys)). Selects Epochal when no provider is named; optional once it is. |
| `EXA_API_KEY` | unset | Exa API key. Selects Exa when no provider is named; required for `SGLANG_WEB_SEARCH_PROVIDER=exa`. |
| `SGLANG_WEB_SEARCH_NUM_RESULTS` | `10` | Search results per query (`1`-`20`). |
| `SGLANG_WEB_SEARCH_MAX_CALLS` | `8` | Server-side web tool calls per request. |

## Limitations

- Built-in web search and fetch are not supported under prefill-decode disaggregation (`--disaggregation-mode=prefill|decode`), with `n > 1`, or on `/v1/responses` with `background=True`.
- Non-GPT-OSS models must run with `--tool-call-parser`; a request that asks for web search is rejected without it.
- The model's prompt must come from its own chat template. A server started with a named `--chat-template` conversation template is rejected, because those templates cannot render the `role="tool"` messages the search results are replayed as.
- On `/v1/chat/completions`, per-generation echoes of the answer are rejected: `logprobs`, `return_token_ids`, `return_prompt_token_ids`, `return_meta_info`, `return_hidden_states`, `return_routed_experts`, `return_cached_tokens_details`, `return_spec_tokens_details`, and the `return_input_ids_in_sglext` / `return_output_ids_in_sglext` extensions. An answer spans several generations, including the hidden search and fetch calls, so each of these reports one turn of it: the token ids would expose the calls the caller never sees, and the rest would describe a turn the caller cannot tell apart from the answer. The token-id extensions are rejected the same way when they are asked for by the `x-sglext-return-input-ids` / `x-sglext-return-output-ids` headers or by a server started with `--return-input-ids` / `--return-output-ids`.
- Streaming on `/v1/responses` buffers each generation turn before emitting its SSE events.
- On `/v1/responses`, `include=["message.output_text.logprobs"]` is rejected for the same reason: the logprobs would cover one turn of the answer, the server's own web tool calls among them.
- Prior `web_search_call` items are dropped when a request replays a conversation via `previous_response_id`.
