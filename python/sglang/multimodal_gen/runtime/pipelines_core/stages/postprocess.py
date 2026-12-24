# SPDX-License-Identifier: Apache-2.0
"""Model tensor postprocessing, independent of media encoding and HTTP I/O.

Stage boundary:
    PostprocessStage (RoleType.DECODER, GPU/SYNC model tensor transforms)
        -> [optional neural frame enhancement]
        -> MediaEncodeStage (RoleType.POSTPROCESSOR, MEDIA_CODEC, async/streaming)
"""

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage


class PostprocessStage(PipelineStage):
    """Apply model-specific decoded tensor transforms on the decoder role.

    Keeps pixel-space model math separate from asynchronous CPU/codec media
    serialization handled by :class:`MediaEncodeStage`.
    """

    @property
    def role_affinity(self):
        return RoleType.DECODER

    def process(self, batch, server_args):
        config = server_args.pipeline_config
        frames = config.post_decoding(batch.output, server_args)
        return config.postprocess_decoded_batch(frames, batch, server_args)

    def forward(self, batch, server_args):
        paths = batch.extra.get("decoded_output_paths")
        return OutputBatch(
            output=self.process(batch, server_args)
            if paths is None and batch.output is not None
            else None,
            output_file_paths=paths,
            audio=batch.audio,
            audio_sample_rate=batch.audio_sample_rate,
            trajectory_timesteps=batch.trajectory_timesteps,
            trajectory_latents=batch.trajectory_latents,
            rollout_trajectory_data=batch.rollout_trajectory_data,
            trajectory_decoded=batch.extra.get("trajectory_decoded"),
            metrics=batch.metrics,
            usage=batch.usage,
        )

    def run_grouped_requests(self, batches, server_args):
        return [self.forward(batch, server_args) for batch in batches]
