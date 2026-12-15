{
  "_metadata": {
    "flashinfer_version": "0.7.2",
    "cuda_version": "13.4",
    "cublas_version": "13.8.1",
    "gpu": "NVIDIA VR NVL72",
    "sm": "10.7"
  },
  "trtllm_fp4_block_scale_moe": {
    "hidden_size": 2560,
    "intermediate_size": 640,
    "num_experts": 512,
    "top_k": 10,
    "decode": {
      "4": [
        8,
        113
      ],
      "8": [
        8,
        111
      ],
      "16": [
        8,
        111
      ],
      "32": [
        8,
        111
      ],
      "64": [
        16,
        92
      ],
      "128": [
        16,
        92
      ],
      "256": [
        32,
        125
      ]
    },
    "split_k_tactics": [
      [
        8,
        54
      ],
      [
        8,
        56
      ],
      [
        8,
        114
      ],
      [
        8,
        116
      ],
      [
        8,
        174
      ],
      [
        8,
        176
      ],
      [
        8,
        234
      ],
      [
        8,
        236
      ],
      [
        8,
        264
      ],
      [
        8,
        266
      ],
      [
        8,
        294
      ],
      [
        8,
        296
      ],
      [
        8,
        324
      ],
      [
        8,
        326
      ],
      [
        8,
        354
      ],
      [
        8,
        356
      ]
    ]
  }
}
