# Diffusion security review, 2026-12-10 UTC

Official upstream main at review cutoff: 371db3c1e15260ebc39ac9b74c71bf67fc28300d.
The annotated v1.0.0 tag peels to 168f85b3a1d85935da845cef2dd7fdd777329db1.
The review starts with the November 7 credential-redaction change e93aacbd06.
Sources: [1.0 tracker](https://github.com/sgl-project/sglang/issues/50045),
[release notes](https://github.com/sgl-project/sglang/releases/tag/v1.0.0),
and upstream Git history. Status below describes source inspection unless a test is specified.

| Upstream change | Diffusion evidence and disposition |
| --- | --- |
| #48518, #49761 | ServerArgs marks the API keys repr=False, the logging sanitizer skips such dataclass fields, and /server_info constructs a five-field response. HiCache-specific dumps and gRPC belong to the LLM backend. No exhaustive inspection of storage plugins or runtime crash output. |
| #49894, #49895, #49896, #50559, #50586, #52929 | create_app installs shared auth middleware after registering its routers. It reads auth_levels.json, checks HTTP and WebSocket requests and distinguishes forced-admin routes. ServerArgs accepts the CLI flags and reads the admin environment fallback. LLM tokenizer workers and internal peer messages are separate transports. Existing test_http_server_auth.py covers the default app's route declarations and a weight route. |
| #51738 | Both runtimes use shared remote-media policy. Diffusion configures it at launch and in workers. Remote URL restrictions, domain exceptions, time and size limits have Diffusion unit tests. |
| #45558 | Ported. Diffusion server flags configure the shared canonical path policy. The first read of client media produces a request-owned snapshot. Decoders and prompt enhancement receive that copy. Explicit media fields, action images and structured in-tree model references are handled before model defaults are applied. Successful server uploads are recorded per request. Video job cleanup owns its staging files. |
| #52984, #55425, #37449 | The main tree uses shared request accounting, decoded-media checks and sanitized media errors in several loaders. This branch applies shared accounting to base64 action observations, bounds RGB conversion and uses generic decoder errors on the changed paths. HTTP regression tested with a synthetic PNG and mocked inference. |
| #49290, earlier #36854 | Restricted internal request decoder derives from SafeUnpickler. Wildcard HTTP host handling for the scheduler ingress was hardened separately. The request decoder file is identical in the tag and the reviewed main. |
| #51786, #51954, #51987 | Existing Diffusion tenant-scoped media jobs and privacy middleware, limited codec subprocess environment, and operator guidance for workload credentials. |
| #51564, #52617, #52370 | Existing Diffusion rollout parameter restrictions, validation of diffusers overrides and operator opt-in for request-triggered profiling. |
| #52924, #52925 | The shared example monitoring stack controls listener bindings and Grafana credentials. Its controls apply to deployments using that example. |
| #52987, #54580, #48512 | Rust frontend configuration and request accounting. Diffusion uses the Python frontend. Python's aggregate byte budget is fixed. |
| #51398, #52926, #53185, #56373 | LLM scheduler memory lifecycle, token/page tables and preprocessing-cache error isolation operate on LLM-specific resources. No equivalent port established. |
| #48800, #47545 | LLM request logging summarizes media and handles token-watermark keys. Diffusion has its own privacy and sampling summaries. No token-watermark port identified. |

## Release and validation limits

Inspect the deployed wheel and image by digest before selecting backports. The v1.0.0 Diffusion HTTP server source lacks the API-key middleware, request media budget and privacy middleware seen on main. The tag also lacks the shared media_budget module and the Motubrain2 implementation. Evaluate #52929, #51738 and #51786 first, then #52984 and #55425 with their dependencies. Apply action-specific changes only where the corresponding routes and shared primitives exist. Verify restricted IPC decoding before considering #49290 since the tag already has its implementation.

The local FastAPI TestClient ran the Motubrain2 JSON route with the repository's real protocol and budget helpers. A 2x2 PNG succeeded, two camera inputs sharing a one-image allowance returned 400, and a decoded allowance below 12 RGB bytes returned 400. Import-time model dependencies, inference and response formatting were mocked. The ordinary unittest invocation failed at import (missing tqdm), and torch is absent. Full CLI/server startup, WebSocket sessions, GPU execution and shipped artifacts remain unverified.

## Local path policy verification

The CPU tests exercised the real Vertex and OpenAI video routers and the shared local file reader with synthetic media. A 2×3 image under an allowed directory reached PIL; another file received HTTP 400 before dispatch. A file-allowlisted video returned a queued response. Its snapshot retained the original bytes after the synthetic source changed, then disappeared on job cleanup. With local reads disabled, a multipart video upload queued normally and a separate request naming the upload received 400. The same synthetic out-of-root image was rejected when named by a caller and accepted when supplied as a model default. Unit assertions cover the default, an empty allowlist and the domain-only configuration. Five regression tests passed, including the prior action byte-budget test. Four additional smoke assertions ran the real local-media CLI registration statements, explicit argument extraction and process-policy configuration with controlled dependencies. Inference, codecs for video, job dispatch, storage and GPU imports were mocked. The tests do not establish behavior on a multi-host shared scratch volume.

For 1.0.x, check whether the target build includes the shared canonical file opener and bounded read implementation from #45558. The v1.0.0 tag predates that change. Backport the shared policy and relevant server configuration plus the frontend admission and upload handling for routes present in the target. Verify operator-supplied input mounts, scratch-volume visibility, the file cap and documented domain-only default on a packaged build. Preserve the existing restrictions on URI schemes for each route.
