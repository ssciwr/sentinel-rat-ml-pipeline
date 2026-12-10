# Development setup and tests

Use Python 3.13 or later and `uv`. See [prerequisites and repository checkout](../introduction.md) if you are setting up for the first time.

From the repository root, install the development dependencies and run the test suite.

```bash
uv sync --extra dev
uv run --extra dev pytest
```

Add coverage flags to report line or branch coverage.

```bash
uv run --extra dev pytest --cov=ml_pipeline --cov-report=term-missing
uv run --extra dev pytest --cov=ml_pipeline --cov-report=term-missing --cov-branch
```

Run `pre-commit run import-linter --all-files` with pre-commit installed to check the [layer contracts](architecture.md#architecture-checks).

The YOLO tests download two small pretrained models into the pytest cache on first use. The session, service, and API tests use the [test-only tiny backend](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/tests/support/tiny_models.py), with one test exercising a failed Hub download of YOLO weights. ONNX tests use locally generated bundles from the `onnx_bundles` fixture in [tests/conftest.py](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/tests/conftest.py).

## Optional integration tests

Run the real SpeciesNet inference tests and the Docker end-to-end tests with their environment flags.

```bash
RUN_SPECIESNET_INTEGRATION=1 uv run --extra dev pytest
RUN_E2E=1 uv run --extra dev pytest tests/e2e
```

The [end-to-end tests](https://github.com/ssciwr/sentinel-rat-ml-pipeline/tree/main/tests/e2e) build the service image, run it, and call it over HTTP. They require a Docker daemon and CLI. The Docker SDK for Python runs the containers, while the CLI builds the image with BuildKit. [Docker SDK BuildKit issue](https://github.com/docker/docker-py/issues/2230).

The first end-to-end run downloads about 1 GB of baseline models plus a classifier of about 40 MB and a detector of about 10 MB from Hugging Face. Subsequent runs reuse the `sentinel-rat-e2e-models` volume and the image `sentinel-rat-ml-pipeline:e2e`. The stock YOLO weights are downloaded into the container on each run, so those tests need network access every time.

## Preview and build the documentation

From the repository root, start the Zensical preview server or run the strict build used by CI. Both commands use an isolated environment with the `docs` dependency group.

```bash
uv run --isolated --only-group docs zensical serve
uv run --isolated --only-group docs zensical build --clean --strict
```

The build writes the site to `build/docs`. The [documentation workflow](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/.github/workflows/docs.yml) checks pull requests to `main` and publishes successful builds from `main`. For publishing, select **GitHub Actions** as the source in **Settings → Pages**. [GitHub Pages publishing settings](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

Follow the coding guidelines and test-driven implementation and review workflow in [AGENTS.md](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/AGENTS.md#workflow).
