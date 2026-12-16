# Allow loading models saved with a newer Keras (ignore constructor args this Keras doesn't know)
try:
    from keras.src.initializers import random_initializers as _ri
    from keras.src.layers.layer import Layer as _Layer

    def _drop_kwargs(cls, names):
        original = cls.__init__

        def init(self, *args, **kwargs):
            for name in names:
                kwargs.pop(name, None)
            original(self, *args, **kwargs)

        cls.__init__ = init

    # newer initializers: input_axes / output_axes
    for _name in dir(_ri):
        _cls = getattr(_ri, _name)
        if isinstance(_cls, type) and issubclass(_cls, _ri.VarianceScaling) and "__init__" in _cls.__dict__:
            _drop_kwargs(_cls, ("input_axes", "output_axes"))

    # newer layers (all of them): quantization_config, BatchNormalization renorm options
    # (all unused in the saved model: None / False, so dropping them is safe)
    _drop_kwargs(_Layer, ("quantization_config", "renorm", "renorm_clipping", "renorm_momentum"))
except Exception:
    pass