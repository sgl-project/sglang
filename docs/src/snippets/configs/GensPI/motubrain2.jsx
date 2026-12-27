export const config = {
  modelName: "Motubrain 2.0",
  supportedHardware: ["b200", "h200", "h100"],
  groupHardware: false,
  runModes: () => ["python"],
  showPlaygroundLink: false,
  github: { cookbookModel: "GensPI/Motubrain2.0-Distill" },
  matchDims: [],

  overlayDims: [
    {
      id: "weights",
      title: "Checkpoint",
      scope: "base",
      default: "distill",
      description:
        "Choose the embodiment and policy checkpoint. Active camera keys and action dimensions load from profile.json at startup.",
      options: [
        {
          id: "distill",
          label: "Distill",
          subtitle: "Astribot 24x25",
          recommended: true,
        },
        {
          id: "base",
          label: "Base",
          subtitle: "Astribot 24x25",
        },
        {
          id: "piper",
          label: "Base-AgileX-Piper",
          subtitle: "PiPER 24x14 (profile)",
        },
      ],
    },
    {
      id: "precision",
      title: "Precision",
      scope: "serve",
      default: "native",
      description:
        "BF16 is the runtime default. Standalone MXFP8 requires Blackwell (B200), a local bundle, eager mode, and motubrain2[mxfp8].",
      learnMore: "#4-limitations",
      options: [
        {
          id: "native",
          label: "BF16",
          recommended: true,
          description: "Default mixed precision with model.safetensors.",
        },
        {
          id: "mxfp8",
          label: "MXFP8 (standalone)",
          disabled: (s) => s.hw !== "b200" || s.source !== "local",
          disableReason: (s) =>
            s.hw !== "b200"
              ? "Standalone MXFP8 parity was reported on Blackwell (B200) with motubrain2[mxfp8]."
              : "Standalone MXFP8 weights and manifest are pending Hugging Face upload. Select Local directory under Model source first.",
          description:
            "Loads a complete local standalone MXFP8 bundle with materialize_dtype bf16 and compile false.",
        },
      ],
    },
    {
      id: "source",
      title: "Model source",
      scope: "serve",
      default: "hub",
      description:
        "Registered GensPI Hugging Face IDs auto-detect Motubrain2Pipeline. Pass --pipeline-class-name Motubrain2Pipeline for local directories without model_index.json.",
      learnMore: "#4-limitations",
      options: [
        {
          id: "hub",
          label: "Hugging Face",
          recommended: true,
          description:
            "Uses the registered GensPI checkpoint ID with automatic pipeline detection.",
        },
        {
          id: "local",
          label: "Local directory",
          description:
            "Loads a local policy folder and sets --pipeline-class-name Motubrain2Pipeline explicitly.",
        },
      ],
    },
    {
      id: "conditioning_cache",
      title: "Conditioning cache",
      scope: "serve",
      default: "on",
      description:
        "Caches frozen encoder outputs and text embeddings for identical observations and instructions.",
      learnMore: "#4-limitations",
      options: [
        {
          id: "on",
          label: "Enabled (default)",
          recommended: true,
          description: "Matches the runtime default with exact observation reuse.",
        },
        {
          id: "off",
          label: "Disabled",
          soft: true,
          softReason:
            "Disabling conditioning cache bypasses exact reuse outside the runtime default.",
          description: "Recomputes encoder features on every request.",
        },
      ],
    },
    {
      id: "request_type",
      title: "Request",
      scope: "request",
      default: "metadata",
      description:
        "Inspect active camera keys and action dimensions first, then send HTTP MessagePack or WebSocket observations.",
      learnMore: "#3-api-usage",
      options: [
        {
          id: "metadata",
          label: "Metadata (GET)",
          recommended: true,
          description:
            "Queries camera keys, observation frame count, state width, action shape, and active precision.",
        },
        {
          id: "generate",
          label: "Action JSON (POST)",
          soft: true,
          softReason:
            "Replace camera keys, observation_frames clips, and state length, and add camera_extrinsic or history_cameras when required by /v1/actions/metadata. Prefer the metadata-driven Python clients in Section 3.",
          description:
            "Template HTTP JSON request. Use the metadata-driven MessagePack or WebSocket clients in Section 3 for robot control.",
        },
      ],
    },
  ],

  commandBuilder: {
    defaultSelection: {
      hw: "b200",
      nodes: 1,
      gpus_per_node: 1,
      topology_mode: "auto",
      tp_size: 1,
      ulysses_degree: 1,
      ring_degree: 1,
    },
    resource: {
      limits: {
        nodes: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
        gpus_per_node: {
          min: 1,
          max: 1,
          disabledWhen: () => true,
          disabledValue: 1,
        },
      },
      verifiedRecipes: [
        {
          id: "b200-1gpu-documented",
          hw: "b200",
          nodes: 1,
          gpus_per_node: 1,
          tp_size: 1,
          ulysses_degree: 1,
          ring_degree: 1,
          precision: "native",
          source: "hub",
          conditioning_cache: "on",
          default: true,
          unverified: true,
        },
      ],
      autoTopology: () => ({ tp_size: 1, ulysses_degree: 1, ring_degree: 1 }),
      validateTopology: (s, t) => {
        const errors = [];
        if (!config.supportedHardware.includes(s.hw)) {
          errors.push("Select a supported GPU for Motubrain 2.0.");
        }
        if (
          Number(s.nodes) !== 1 ||
          Number(s.gpus_per_node) !== 1 ||
          Number(t.tp_size) !== 1 ||
          Number(t.ulysses_degree) !== 1 ||
          Number(t.ring_degree) !== 1
        ) {
          errors.push(
            "Motubrain 2.0 runs as a single-GPU monolithic policy worker (1 node, 1 GPU, TP 1, SP 1, DP 1).",
          );
        }
        if (s.precision === "mxfp8" && s.hw !== "b200") {
          errors.push(
            "Standalone MXFP8 requires Blackwell (B200) and motubrain2[mxfp8].",
          );
        }
        if (s.precision === "mxfp8" && s.source !== "local") {
          errors.push(
            "Standalone MXFP8 requires a complete local bundle (Hugging Face MXFP8 files are pending upload).",
          );
        }
        return errors;
      },
    },
    resolveDeployment: (s) => {
      const resource = config.commandBuilder.resource;
      const topology =
        s.topology_mode === "manual"
          ? {
              tp_size: Number(s.tp_size),
              ulysses_degree: Number(s.ulysses_degree),
              ring_degree: Number(s.ring_degree),
            }
          : resource.autoTopology(s);
      const errors = resource.validateTopology(s, topology);
      const hubModel =
        {
          distill: "GensPI/Motubrain2.0-Distill",
          base: "GensPI/Motubrain2.0-Base",
          piper: "GensPI/Motubrain2.0-Base-AgileX-Piper",
        }[s.weights] || "GensPI/Motubrain2.0-Distill";
      const modelArg =
        s.source === "local" ? "'{{LOCAL_MODEL_PATH}}'" : hubModel;
      const flags = [`--model-path ${modelArg}`];
      if (s.source === "local") {
        flags.push("--pipeline-class-name Motubrain2Pipeline");
      }
      flags.push("--pipeline-config-path '{{PIPELINE_CONFIG}}'");
      if (s.precision === "mxfp8") flags.push("--mxfp8");
      if (s.conditioning_cache === "off") {
        flags.push("--disable-conditioning-cache");
      }
      flags.push("--host {{HOST_IP}}", "--port {{PORT}}");

      const warnings = [];
      if (s.hw !== "b200") {
        warnings.push(
          "Historical author-reported HTTP parity covered 1x B200 only. Other NVIDIA GPUs are unverified.",
        );
      } else {
        warnings.push(
          "Historical author-reported 1x B200 parity covered local bundles. Generated picker commands stay unverified until motubrain2, profile.json, and PT3 stats are publicly released.",
        );
      }
      if (s.conditioning_cache === "off") {
        warnings.push(
          "Exact conditioning reuse is enabled by default in the runtime.",
        );
      }

      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified: false,
        flags,
        builder: {
          topology,
          resolvedSettings: {
            precision: s.precision === "mxfp8" ? "MXFP8 (standalone)" : "BF16",
            source: s.source === "local" ? "Local directory" : "Hugging Face",
            conditioning_cache:
              s.conditioning_cache === "off" ? "Disabled" : "Enabled",
          },
          topologySummary: "Single-GPU monolithic policy (TP 1, SP 1, DP 1)",
          errors,
          warnings,
          verification: {
            serve: errors.length ? "error" : "unverified",
            request: errors.length ? "error" : "unverified",
          },
        },
      };
    },
  },

  modelNames: { default: "GensPI/Motubrain2.0-Distill" },
  placeholders: {
    PIPELINE_CONFIG: {
      target: "command",
      label: "Pipeline config JSON",
      default: "/path/to/sglang.json",
    },
    LOCAL_MODEL_PATH: {
      target: "command",
      label: "Local bundle directory",
      default: "/path/to/motubrain2-bundle",
      showWhen: (s) => s.source === "local",
    },
    HOST_IP: { target: "command", label: "Bind host", default: "127.0.0.1" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },
  curl: (s) => {
    if (s.request_type === "generate") {
      const body = {
        input: {
          task: "pick up the cup and place it on the tray",
          observation: {
            images: {
              head: { b64_json: "<BASE64_PNG>" },
            },
            state: [0.0],
            session_id: "episode-0",
            reset: true,
          },
        },
        parameters: { seed: 42 },
      };
      return `curl -sS --fail-with-body -X POST http://{{CURL_HOST}}:{{CURL_PORT}}/v1/actions/generations \\
  -H 'Content-Type: application/json' \\
  -d '${JSON.stringify(body, null, 2)}'`;
    }
    return "curl -sS http://{{CURL_HOST}}:{{CURL_PORT}}/v1/actions/metadata";
  },
  cells: [],
};
