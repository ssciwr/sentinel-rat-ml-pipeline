# Overview

The service runs a detector and a classifier together in a session. Choose the model types independently in their deployment configs. The service loads the initial session on demand and can replace it through the API while it is running.

## HTTP and deployment

- [HTTP API](api.md) describes the analysis, session and liveness endpoints, including requests, responses and errors.
- [Sessions](sessions.md) explains startup, replacement, recovery and access to model configuration.
- [Model deployment configs](model-configs.md) lists the available model types and shared config keys.
- [Docker deployment](docker.md) covers environment settings, volumes, local bundles and Compose.
- [Operating workflows](workflows.md) walks through setup, model changes, results and logs.

## Model tracks

| Track | Model source | Typical use |
| --- | --- | --- |
| [SpeciesNet](speciesnet.md) | Local model folder or SDK download | Run the SpeciesNet validation baseline with MegaDetector and a crop classifier. |
| [Ultralytics YOLO and YOLO26](yolo26.md) | Local weights, an Ultralytics asset or a Hugging Face Hub file | Run role-specific Ultralytics detection or classification weights. |
| [ONNX](onnx.md) | A local bundle or a Hugging Face Hub repository pinned to a commit | Deploy a custom ONNX graph with an explicit input, output and preprocessing contract. |

## Operating limits

- Inference is sequential and CPU-only, including when a request lists several image paths. The deployment target has no GPU.
- Send requests from one client, one at a time. Session initialization and replacement have no locking.
- The service has no built-in authentication. Review the [security guidance](sessions.md#security) before exposing its port or granting access to model files.
- Taxonomy comes from the SpeciesNet label file, the YOLO `classes` config or the ONNX bundle manifest. The same taxonomy applies to all images regardless of location. SpeciesNet's own geofencing can roll disallowed results up to higher ranks. The service uses the classifier's taxonomy and its own [confidence and rollup rules](api.md#post-apiv1analyze).
- The service uses classifier probabilities directly. For a calibrated ONNX model, include calibration in the graph and document it in the [bundle's model card](onnx.md#calibration).
