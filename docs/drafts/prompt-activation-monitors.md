# RFC: prompt applicability and prompt-scoped activation monitor results

Some probes are trained on the last position of a prompt with a particular
tokenizer and framing. Iris already returns that position in score row zero
when generation commits its first output token. A client that controls prompt
construction can select that row today. This proposal is for clients that need
the server to establish whether the probe applies to the prompt it executed.

## Proposed behavior

Add a separate request opt-in, `return_prompt_activation_monitors`. Return a
map keyed by monitor name under `meta_info.prompt_activation_monitors`. Each
entry would contain either a finite score vector with its output descriptors or
an `unavailable` status and a reason. The existing token-aligned API would keep
its current meaning. Clients could request both independently.

For a stream, emit each prompt result once, as soon as the first committed row
is available. If generation ends before that row arrives, emit an unavailable
result in the terminal response. This covers zero-token requests without adding
a model forward. A request that finishes without a deliverable response needs
only normal cleanup.

## Invasive changes requiring separate review

- **Tokenizer and request lifecycle.** Check framing and content bounds against
  the original token IDs, and record whether truncation or session reconstruction
  changed the input. Keep this decision per request and perform the checks only
  on opt-in. A session label alone does not reconstruct the prompt.
- **Startup validation.** Have each loaded monitor expose its optional policy
  through the monitor interface. Bind the policy to the resolved model revision,
  tokenizer fingerprint, and actual configuration and weights digests. Use the
  startup handshake to compare identities across processes before serving.
- **Score transport.** Reuse the committed row zero and its validity bit. First
  establish which execution modes can reliably identify that row for the full
  prompt, including prefix reuse, chunked prefill and speculative decoding.
  If a mode cannot establish provenance, return unavailable. Adding per-row
  metadata would require separate evidence of need and a measurement of IPC cost.
- **Public response format.** Define the new opt-in and one-time streaming
  field together across the Python engine and native HTTP endpoint. Leave token
  offsets and the delivery cadence of existing monitor scores intact.

## Before implementation

Agree on the public field and unavailable reasons, and on the initial supported
execution modes. Validate one eligible and one ineligible prompt, including a
stream that ends without a score. Measure tokenizer cost with reporting enabled
and disabled before expanding support.
