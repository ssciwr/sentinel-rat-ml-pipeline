# Operating workflows

## Set up and verify the service

1. Choose a [deployment config](model-configs.md) for each role. The [SpeciesNet baseline](speciesnet.md#baseline-configs) has both configs ready to use. The detector must be able to emit `animal` after applying any `label_map`.
2. Set `DETECTOR_CONFIG` and `CLASSIFIER_CONFIG` to the YAML file paths and set `WATCH_FOLDER_DOCKER` to the image directory. Use paths visible to the running process, including [container paths](docker.md#configuration) when deploying with Docker.
3. Start the service using the [quick start](../introduction.md#quick-start) or [Docker instructions](../introduction.md#basic-docker-deployment). Call `GET /health` to verify that HTTP is up.
4. Call [`GET /api/v1/session`](api.md#get-apiv1session) to load both models and verify their identity, weight sources and config origins in the model cards. Allow time for the first download. If the response is `503`, check its `detail` and the [service logs](#inspect-logs), then retry after fixing the reported problem.

## Change the running models

1. Put new weights or bundles where the server can read them. In Docker, use the [`/models` volume](docker.md#adding-a-model-on-the-server) for artifacts that should survive container replacement.
2. Edit the configured YAML files and send [`POST /api/v1/session`](api.md#post-apiv1session) without a body to reload both roles. For a temporary switch, send a JSON body containing the `detector` config, the `classifier` config or both. Each omitted role is built from its configured YAML file.
3. Check both model cards in the response. The service keeps the previous session when a replacement fails. An uploaded config lasts until the next successful replacement or restart. Put the config in a YAML file selected by the service environment to use it after a restart.

## Interpret analysis results

Send the requested paths relative to the watch folder to [`POST /api/v1/analyze`](api.md#post-apiv1analyze). Each returned image includes both model identities and the list of detections, ordered by detector confidence. Bounding box corners are normalized to the image. Only detections labelled `animal` are classified. When no class passes the confidence threshold, the classifier may return a higher taxon using the [classification rollup](api.md#post-apiv1analyze).

| Response | Meaning |
| --- | --- |
| An image appears with `detections: []` | The service processed the image and returned no detections that met the threshold. |
| A detection has `classifications: []` | A non-`animal` detection or an animal crop for which no candidate or rollup reached the classification threshold. |
| A requested image is absent from `results` | The image was skipped. The server logs the reason and continues with subsequent paths. If every image is skipped the response still has status `200` and `results` is empty. |
| HTTP `500` | A model failed while processing a loaded image. Check the service logs for the traceback. |

## Inspect logs

For a host run, read the terminal where Uvicorn is running. For Docker, use the command that matches your deployment.

```bash
docker logs -f sentinel-rat
docker compose logs -f ml-pipeline
```

| Symptom | What to look for |
| --- | --- |
| An image is absent from `results` | `Skipping <path>` in the analysis log, with the path error or image decoding failure. |
| The initial session returns `503` | `building the session failed` and a traceback. The response's `detail` gives the config or download error. |
| A replacement returns `422` | `the requested session config is invalid` when the replacement model configs fail. For HTTP request validation errors, read the validation details in the response. |
| A replacement returns `502` | `building the requested session failed` and the download traceback. Check the [known session build failure cases](sessions.md#lifecycle-and-behaviour) for partial downloads and misclassified transfer errors. |
