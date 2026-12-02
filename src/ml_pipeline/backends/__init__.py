"""The model backends: build detectors and classifiers from configs and run them on one image.

Every model follows one contract:

- each backend class is a `core.Detector` or `core.Classifier` built from loaded artifacts by its
  keyword-only constructor. Its `Config` class validates a config once; its `from_config`
  classmethod only loads the artifacts the parsed config names and calls the constructor
  (`ml_pipeline.registry` finds the class a config's `type` names);
- `meta` (`ModelMeta`: info, confidence limit, weights, card) names the model in API responses;
- model artifacts come from a local path or the Hugging Face Hub. ONNX uses a bundle with a
  versioned serving manifest; the other backends use their existing weights and config;
- each backend preprocesses inside its raw hook with the model's torchvision v2 transforms or its
  own built-in transforms;
- `predict(image)` takes one RGB PIL image (loading files is the caller's job) and returns
  `(probabilities, payload)`: detectors return box scores and labelled `Detection`s,
  classifiers return the full probability vector and `Classification`s (of the classes that
  reach the confidence limit or, if none does, of higher taxa, see `core.rollup`).

There is no batching: every call processes one image. All inference runs on CPU.
"""
