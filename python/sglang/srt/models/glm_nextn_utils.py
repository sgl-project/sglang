def glm_nextn_layer_prefix(config) -> str:
    if not hasattr(config, "num_nextn_predict_layers"):
        raise ValueError("num_nextn_predict_layers is not in the config")
    assert config.num_nextn_predict_layers == 1, "Only 1 nextn layer is supported"
    layer_id = 0 if config.num_hidden_layers == 1 else config.num_hidden_layers
    return f"model.layers.{layer_id}"


class GlmNextNWeightPrefixMixin:
    @property
    def required_weight_prefix(self) -> str:
        return glm_nextn_layer_prefix(self.config) + "."
