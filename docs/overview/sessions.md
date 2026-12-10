# Sessions

## What a session is

The running detector and classifier form the **session**. It is the only state the service keeps. Besides the two loaded models it records the configs they were built from (and whether each came from a file or from a request) and the time of creation. Everything that needs a model (`/analyze` and `GET /api/v1/session`) uses the current session.

A session is immutable: it is replaced as a whole, never changed in place.

## Lifecycle and behaviour

- **Configuration.** The model configs are YAML files named by the environment variables `DETECTOR_CONFIG` and `CLASSIFIER_CONFIG` (an empty value counts as unset). The service reads the process environment only; it does not load `.env` files. Load one yourself, e.g. `docker run --env-file .env ...` or `set -a; . ./.env; set +a`. [`.env.example`](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/.env.example) points at the baseline configs.
- **Lazy build.** The server starts without models. The session is built on the first request that needs it and reused afterwards. That first request loads the models, and downloads them if necessary, before it answers.
- **Build failure.** If the session cannot be built (setting unset, config file unreadable or invalid, model download failure), `GET /api/v1/session` and `POST /api/v1/analyze` answer **503** with the reason. Nothing is cached: the next request tries again, so fixing the config file or the network is enough (but see the second known limitation below).
  Known limitations:
  - A network failure during an Xet-backed Hugging Face file transfer (SpeciesNet `hf:` ids and `hf_repo`) is reported as a config error (422 on `POST /session`) instead of a download failure (502).
  - The SpeciesNet SDK writes the MegaDetector weights from GitHub straight to their final file. If that download is interrupted, the partial file is reused and later builds fail (422 or 500) although the network is back. To recover, delete `https___github.com_agentmorris_MegaDetector_releases_download_v5.0_md_v5a.0.1.pt` (the URL from `info.json` as a file name) from the model folder in the download cache (in Docker under `/models/cache/kagglehub` for `kaggle:` ids). The detector and the classifier model each have their own folder and copy.
- **Replacement.** `POST /api/v1/session` builds a new session next to the running one. Only when both models are built does it replace the old session. A failed build (422 or 502) leaves the old session untouched.
- **Restart.** A restarted server has no session until the first request builds one from the environment. Sessions created with uploaded configs are not persisted.
- **Concurrency.** There is no locking: the service is built for one client that sends requests one at a time.

## Querying and replacing the session

| Goal | Call |
| --- | --- |
| See the running models and when they were built | [`GET /api/v1/session`](api.md#get-apiv1session) |
| Reload both models from their config files | [`POST /api/v1/session`](api.md#post-apiv1session) without a body |
| Switch one or both models without a config file | [`POST /api/v1/session`](api.md#post-apiv1session) with a `detector` and/or `classifier` config |
| Check that the server is up | [`GET /health`](api.md#get-health) |

## Security

Model configs choose the artifacts the server loads. Some backends deserialize pickled checkpoints, which can run code when loaded. Use trusted model sources and restrict the session endpoint to trusted clients. The service has no authentication of its own; run it on a trusted network or behind a reverse proxy that restricts `POST /api/v1/session`.

In Docker, the container can modify everything in the writable `/models` mount (configs, bundles, weights, caches) and such changes persist; a malicious pickled checkpoint, for example, can rewrite them. Anyone with write access to `/models` controls what the server loads, so treat that access like access to the session endpoint. A Hub login inside the container would also store its token under `HF_HOME` in this volume.
