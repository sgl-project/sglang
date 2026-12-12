def nextn_layer_id(config) -> int:
    if not hasattr(config, "num_nextn_predict_layers"):
        raise ValueError("num_nextn_predict_layers is not in the config")
    assert config.num_nextn_predict_layers == 1, "Only 1 nextn layer is supported"
    return 0 if config.num_hidden_layers == 1 else config.num_hidden_layers


def get_nextn_layer_prefix(config) -> str:
    return f"model.layers.{nextn_layer_id(config)}"


class NextNWeightPrefixMixin:
    @property
    def required_weight_prefix(self) -> str:
        return get_nextn_layer_prefix(self.config) + "."
