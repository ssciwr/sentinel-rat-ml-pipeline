# Sentinel Rat ML Pipeline

[![CI](https://github.com/ssciwr/sentinel-rat-ml-pipeline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ssciwr/sentinel-rat-ml-pipeline/actions/workflows/ci.yml)
[![Documentation](https://github.com/ssciwr/sentinel-rat-ml-pipeline/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/ssciwr/sentinel-rat-ml-pipeline/actions/workflows/docs.yml)
[![codecov](https://codecov.io/gh/ssciwr/sentinel-rat-ml-pipeline/graph/badge.svg)](https://codecov.io/gh/ssciwr/sentinel-rat-ml-pipeline)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

Sentinel Rat ML Pipeline is a CPU-only FastAPI service for analyzing camera-trap images. It detects objects, crops animal detections, and classifies each crop by species. A deployment can pair detectors and classifiers from SpeciesNet, Ultralytics YOLO, and custom ONNX modules.

## Documentation

Browse the [documentation index](docs/index.md) or start with one of these guides.

- [Introduction and quick start](docs/introduction.md)
- [Service overview, HTTP API, model tracks, and deployment workflows](docs/overview/index.md)
- [Developer guide and Python API reference](docs/developer/index.md)
