def built_model(cls, **attrs):
    """Build a model as far as its window rule reads it."""
    model = object.__new__(cls)
    for name, value in attrs.items():
        object.__setattr__(model, name, value)
    return model
