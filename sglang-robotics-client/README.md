# sglang-robotics-client

Standalone Python client for SGLang action-policy serving (`/v1/actions/*`,
`/openpi/policy`). Imports nothing from `sglang`, `torch`, or `PIL`; only
depends on `requests`, `msgpack`, `msgspec`, `numpy`, and `websockets`.

Tracks the server implementation under
`python/sglang/multimodal_gen/runtime/entrypoints/action/`
([#53203](https://github.com/sgl-project/sglang/issues/53203)).

## Installation

```bash
pip install -e sglang-robotics-client
```

## Quick start

```python
import numpy as np
from sglang_robotics_client import HttpActionClient, Observation

obs = Observation(
    task="pick up the cup",
    images={"exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8)},
    state=np.zeros((8,), dtype=np.float32),
)

with HttpActionClient("http://127.0.0.1:30000") as client:
    result = client.generate(obs)
    actions = result.actions  # [action_horizon, action_dim]
```

## Layout

```text
src/sglang_robotics_client/
  __init__.py   public exports
  codec.py      msgpack + numpy (__ndarray__) wire codec
  models.py     msgspec.Struct request and reply types
  metadata.py   /v1/actions/metadata parsing and local request validation
  errors.py     ActionClientError and DeadlineExpiredError
  _wire.py      model <-> server payload translation
  http.py       HttpActionClient (sync: metadata, generate, release_session)
  websocket.py  WebSocketActionClient / AsyncWebSocketActionClient (stubbed)
```

## Behavior

- **Transport:** HTTP uses `requests.Session` with `application/msgpack` by
  default to avoid JSON image encoding. Extra `headers` are accepted for auth.
- **Validation:** `generate()` validates observations and options locally
  against cached `/v1/actions/metadata` before sending (`validate=False` to
  skip). Validation failures raise `ValueError`.
- **Errors and retries:** Inference requests are never retried (observations
  and RTC inputs go stale each control cycle). Timeouts raise `TimeoutError`;
  HTTP 4xx/5xx and transport failures raise `ActionClientError` (with `status`
  and `detail`).
- **WebSocket contract:** Connections are serial (one request in flight) and
  close on non-deadline errors or client-side timeouts so stale replies are
  never read. `deadline_expired` frames raise `DeadlineExpiredError` and keep
  the socket open.

## Tests

```bash
pip install -e "sglang-robotics-client[test]"
pytest sglang-robotics-client/tests                    # unit tests (skips smoke tests)
SGLANG_ACTION_SERVER_URL=http://127.0.0.1:30000 \
  pytest sglang-robotics-client/tests -m smoke        # live server smoke tests
```
