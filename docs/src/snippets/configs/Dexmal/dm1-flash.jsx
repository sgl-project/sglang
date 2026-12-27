export const config = {
  modelName: "DM1-Flash",
  github: { cookbookModel: "Dexmal/DM1-Flash" },
  supportedHardware: ["h200"],
  groupHardware: false,
  runModes: () => ["python", "docker"],
  dockerImages: {
    h200: "lmsysorg/sglang-nightly:dev",
  },
  showPlaygroundLink: false,
  matchDims: [],
  overlayDims: [
    {
      id: "mode",
      scope: "base",
      title: "Reasoning mode",
      default: "no_cot",
      description: "Run low-latency reactive control or generate embodied chain-of-thought reasoning before denoising.",
      learnMore: "#2-model-capabilities",
      options: [
        { id: "no_cot", label: "No CoT", subtitle: "Reactive 10-step flow matching" },
        { id: "cot", label: "CoT", subtitle: "Greedy reasoning with grounding" },
      ],
    },
    {
      id: "robot",
      scope: "base",
      title: "Robot profile",
      default: "piperx",
      description: "Select the kinematic profile for TCP restoration, server-side IK, and camera ordering.",
      learnMore: "#2-model-capabilities",
      options: [
        { id: "piperx", label: "PiperX", subtitle: "Dual-arm, 3 cameras" },
        { id: "arx5", label: "ARX5", subtitle: "Dual-arm, 3 cameras" },
        { id: "aloha", label: "ALOHA", subtitle: "Dual-arm, 3 cameras" },
        { id: "dosw1", label: "DOS-W1", subtitle: "Dual-arm, 3 cameras" },
        { id: "yam", label: "YAM", subtitle: "Dual-arm, 3 cameras" },
        { id: "so101_nexarm", label: "SO101 + NexArm", subtitle: "Composite bimanual, 3 cameras" },
        { id: "nexarm", label: "NexArm", subtitle: "Single-arm, 4 cameras" },
        { id: "franka", label: "Franka", subtitle: "Single-arm, 3 cameras" },
        { id: "so101", label: "SO101", subtitle: "Single-arm, 2 cameras" },
      ],
    },
    {
      id: "parallelism",
      scope: "serve",
      title: "Multi-GPU layout",
      default: "tp",
      description: "Use tensor parallelism to cut single-robot CoT latency and per-GPU VRAM, data parallelism for multi-robot throughput, or hybrid DP x TP.",
      learnMore: "#3-benchmarks",
      options: [
        {
          id: "tp",
          label: "Tensor parallel (latency)",
          subtitle: "Shard VLM and action expert across 1, 2, 4, or 8 GPUs",
          disabled: (s) => ![1, 2, 4, 8].includes(Number(s.gpus_per_node || 1)),
          disableReason: "Tensor parallelism requires 1, 2, 4, or 8 GPUs per node.",
        },
        {
          id: "dp",
          label: "Data parallel (throughput)",
          subtitle: "Independent replicas for multi-robot concurrency",
        },
        {
          id: "hybrid",
          label: "Hybrid DP x TP",
          subtitle: "2 replicas x TP 2 on 4 GPUs (or 2 x TP 4 on 8 GPUs)",
          disabled: (s) => ![4, 8].includes(Number(s.gpus_per_node || 1)),
          disableReason: "Hybrid DP x TP requires 4 or 8 GPUs per node.",
        },
      ],
    },
    {
      id: "precision",
      scope: "serve",
      title: "Projection precision",
      default: "bf16",
      description: "Linear projections and token embeddings run in BF16 by default while norms and action projections stay FP32.",
      learnMore: "#3-benchmarks",
      options: [
        { id: "bf16", label: "BF16 (default)" },
        {
          id: "fp32",
          label: "FP32",
          flags: ["--dit-precision fp32"],
          soft: (s) => {
            const gpus = Number(s.gpus_per_node || 1)
            const par = s.parallelism || "tp"
            return !(
              gpus === 1
              || (gpus === 2 && par === "tp")
              || (gpus === 4 && (par === "tp" || par === "dp"))
            )
          },
          softReason: "Full FP32 projection serving was verified end to end on 1x H200, 2x H200 TP 2, 4x H200 TP 4, and 4x H200 DP 4.",
        },
      ],
    },
    {
      id: "control",
      scope: "request",
      title: "Action space",
      default: "tcp",
      description: "Return canonical contact TCP trajectories or solve bounded damped-LS joint trajectories on the server.",
      learnMore: "#4-request-examples",
      options: [
        { id: "tcp", label: "TCP poses" },
        { id: "joint", label: "Joint targets (server IK)" },
      ],
    },
    {
      id: "request_type",
      scope: "request",
      title: "Request",
      default: "dexinf",
      description: "Send multipart requests to the Dexinf-compatible endpoint, call the SGLang action API, or inspect robot metadata.",
      learnMore: "#4-request-examples",
      options: [
        { id: "dexinf", label: "Dexinf multipart" },
        { id: "actions", label: "SGLang action API" },
        { id: "metadata", label: "Robot metadata" },
      ],
    },
  ],
  commandBuilder: {
    defaultSelection: {
      hw: "h200", nodes: 1, gpus_per_node: 1,
      topology_mode: "auto", tp_size: 1, ulysses_degree: 1, ring_degree: 1,
    },
    resource: {
      limits: {
        nodes: { min: 1, max: 1, disabledWhen: () => true, disabledValue: 1 },
        gpus_per_node: { min: 1, max: 8 },
      },
      verifiedRecipes: [
        {
          id: "h200-1gpu-no_cot",
          hw: "h200", mode: "no_cot", robot: "piperx", parallelism: "tp",
          nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1,
          default: true,
        },
        {
          id: "h200-1gpu-cot",
          hw: "h200", mode: "cot", robot: "piperx", parallelism: "tp",
          nodes: 1, gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-2gpu-tp2-no_cot",
          hw: "h200", mode: "no_cot", robot: "piperx", parallelism: "tp",
          nodes: 1, gpus_per_node: 2, tp_size: 2, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-2gpu-tp2-cot",
          hw: "h200", mode: "cot", robot: "piperx", parallelism: "tp",
          nodes: 1, gpus_per_node: 2, tp_size: 2, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-2gpu-dp2-no_cot",
          hw: "h200", mode: "no_cot", robot: "piperx", parallelism: "dp",
          nodes: 1, gpus_per_node: 2, tp_size: 1, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-2gpu-dp2-cot",
          hw: "h200", mode: "cot", robot: "piperx", parallelism: "dp",
          nodes: 1, gpus_per_node: 2, tp_size: 1, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-4gpu-tp4-no_cot",
          hw: "h200", mode: "no_cot", robot: "piperx", parallelism: "tp",
          nodes: 1, gpus_per_node: 4, tp_size: 4, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-4gpu-tp4-cot",
          hw: "h200", mode: "cot", robot: "piperx", parallelism: "tp",
          nodes: 1, gpus_per_node: 4, tp_size: 4, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-4gpu-dp4-no_cot",
          hw: "h200", mode: "no_cot", robot: "piperx", parallelism: "dp",
          nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-4gpu-dp4-cot",
          hw: "h200", mode: "cot", robot: "piperx", parallelism: "dp",
          nodes: 1, gpus_per_node: 4, tp_size: 1, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-4gpu-dp2-tp2-no_cot",
          hw: "h200", mode: "no_cot", robot: "piperx", parallelism: "hybrid",
          nodes: 1, gpus_per_node: 4, tp_size: 2, ulysses_degree: 1, ring_degree: 1,
        },
        {
          id: "h200-4gpu-dp2-tp2-cot",
          hw: "h200", mode: "cot", robot: "piperx", parallelism: "hybrid",
          nodes: 1, gpus_per_node: 4, tp_size: 2, ulysses_degree: 1, ring_degree: 1,
        },
      ],
      autoTopology: (s) => {
        const gpus = Number(s.gpus_per_node) || 1
        const par = s.parallelism || "tp"
        if (gpus === 1 || par === "dp") {
          return { tp_size: 1, ulysses_degree: 1, ring_degree: 1 }
        }
        if (par === "hybrid") {
          return { tp_size: Math.max(1, Math.floor(gpus / 2)), ulysses_degree: 1, ring_degree: 1 }
        }
        return { tp_size: gpus, ulysses_degree: 1, ring_degree: 1 }
      },
      validateTopology: (s, t) => {
        const errors = []
        const nodes = Number(s.nodes)
        const gpus = Number(s.gpus_per_node)
        const tp = Number(t.tp_size)
        const ulysses = Number(t.ulysses_degree)
        const ring = Number(t.ring_degree)
        if (!config.supportedHardware.includes(s.hw)) errors.push("Select NVIDIA H200.")
        if (nodes !== 1) errors.push("DM1-Flash supports single-node serving.")
        if (!Number.isInteger(gpus) || gpus < 1 || gpus > 8) {
          errors.push("Select between 1 and 8 GPUs per node.")
        }
        if (ulysses !== 1 || ring !== 1) {
          errors.push("DM1-Flash does not support sequence parallelism (keep Ulysses 1, Ring 1).")
        }
        if (![1, 2, 4, 8].includes(tp)) {
          errors.push("DM1-Flash TP size must be 1, 2, 4, or 8.")
        } else if (Number.isInteger(gpus) && gpus >= 1 && gpus % tp !== 0) {
          errors.push(`TP size ${tp} must divide GPUs per node (${gpus}).`)
        }
        if (s.topology_mode !== "manual" && s.parallelism === "hybrid" && ![4, 8].includes(gpus)) {
          errors.push("Hybrid DP x TP requires 4 or 8 GPUs per node.")
        }
        return errors
      },
    },
    resolveDeployment: (s) => {
      const resource = config.commandBuilder.resource
      const topology = s.topology_mode === "manual"
        ? { tp_size: Number(s.tp_size), ulysses_degree: Number(s.ulysses_degree), ring_degree: Number(s.ring_degree) }
        : resource.autoTopology(s)
      const errors = resource.validateTopology(s, topology)
      const gpus = Number(s.gpus_per_node) || 1
      const tp = Number(topology.tp_size) || 1
      const dp = errors.length === 0 && gpus % tp === 0 ? gpus / tp : 1
      const mode = s.mode || "no_cot"
      const robot = s.robot || "piperx"
      const precision = s.precision || "bf16"

      const verifiedSingleBf16 = gpus === 1 && tp === 1 && dp === 1 && precision === "bf16"
        && ["no_cot", "cot"].includes(mode)
      const verifiedMultiBf16 = precision === "bf16" && robot === "piperx" && ["no_cot", "cot"].includes(mode)
        && ((gpus === 2 && ((tp === 2 && dp === 1) || (tp === 1 && dp === 2)))
          || (gpus === 4 && ((tp === 4 && dp === 1) || (tp === 1 && dp === 4) || (tp === 2 && dp === 2))))
      const verifiedFp32 = precision === "fp32" && robot === "piperx" && ["no_cot", "cot"].includes(mode)
        && ((gpus === 1 && tp === 1 && dp === 1)
          || (gpus === 2 && tp === 2 && dp === 1)
          || (gpus === 4 && ((tp === 4 && dp === 1) || (tp === 1 && dp === 4))))
      const verified = errors.length === 0 && s.hw === "h200"
        && (verifiedSingleBf16 || verifiedMultiBf16 || verifiedFp32)

      const flags = [`--model-path ${config.modelNames.default}`]
      if (gpus > 1) flags.push(`--num-gpus ${gpus}`)
      if (dp > 1) flags.push(`--dp-size ${dp}`)
      if (tp > 1) flags.push(`--tp-size ${tp}`)
      flags.push("--host {{HOST_IP}}", "--port {{PORT}}")

      let topologySummary = "Single GPU (TP 1, DP 1)"
      if (gpus > 1 && dp === 1) topologySummary = `${gpus} GPUs (TP ${tp})`
      else if (gpus > 1 && tp === 1) topologySummary = `${gpus} GPUs (DP ${dp})`
      else if (gpus > 1) topologySummary = `${gpus} GPUs (DP ${dp} x TP ${tp})`

      const status = errors.length ? "error" : verified ? "verified" : "unverified"
      return {
        match: { hw: s.hw },
        nnodes: 1,
        verified,
        flags,
        builder: {
          topology,
          topologySummary,
          errors,
          warnings: [],
          verification: { serve: status, request: status },
        },
      }
    },
  },
  modelNames: { default: "Dexmal/DM1-Flash" },
  placeholders: {
    HOST_IP: { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT: { target: "command", label: "Bind port", default: "30000" },
    CURL_HOST: { target: "curl", label: "Server host", default: "127.0.0.1" },
    CURL_PORT: { target: "curl", label: "Server port", default: "30000" },
  },
  curl: (s) => {
    const base = "http://{{CURL_HOST}}:{{CURL_PORT}}"
    const mode = s.mode || "no_cot"
    const robot = s.robot || "piperx"
    const control = s.control || "tcp"
    if (s.request_type === "metadata") {
      return `curl -sS --fail-with-body ${base}/${robot}/metadata`
    }
    const camsByRobot = {
      nexarm: ["left", "right", "top", "wrist"],
      franka: ["camera1", "camera2", "wrist"],
      so101: ["top", "wrist"],
    }
    const cameras = camsByRobot[robot] || ["head", "left_wrist", "right_wrist"]
    const jointWidth = { nexarm: 6, franka: 8, so101: 6, so101_nexarm: 12 }[robot] || 14
    if (s.request_type === "actions") {
      return `python3 - <<'PY' | curl -sS --fail-with-body ${base}/v1/actions/generations \\
  -H 'Content-Type: application/json' --data-binary @-
import json

frame = [[[0, 0, 0]] * 64] * 48
cameras = ${JSON.stringify(cameras)}
obs = {
    "images": {k: frame for k in cameras},
    "state": [0.0] * ${jointWidth},
    "robot": "${robot}",
    "mode": "${mode}",
    "control": "${control}",
    "state_space": "joint",
}
print(json.dumps({"input": {"task": "pick up the blue block", "observation": obs}}))
PY`
    }
    const imageFlags = cameras.map((c) => `  -F "image=@${c}.png"`).join(" \\\n")
    const compositeFlags = robot === "so101_nexarm"
      ? `  -F 'joint_units={"left":"lerobot_degrees","right":"urdf_radians"}' \\\n  -F 'calibration_sha256={"left":"106a649b7b619468bd83195fb19d880659188f3b72bb26f1682a021258156708"}' \\\n`
      : ""
    return `curl -sS --fail-with-body -X POST ${base}/v1/infer \\
  -F 'mode=${mode}' \\
  -F 'robot_type=${robot}' \\
  -F 'output=${control}' \\
  -F 'text=pick up the blue block' \\
  -F 'state_space=joint' \\
  -F 'states=${JSON.stringify(Array(jointWidth).fill(0.0))}' \\
${compositeFlags}  -F 'image_keys=${JSON.stringify(cameras)}' \\
${imageFlags}`
  },
  cells: [],
}
