# Sentinel Rat ML Pipeline documentation

Sentinel Rat ML Pipeline detects animals in camera-trap images and classifies them by species, using a two-stage machine learning pipeline (detection first, then classification on detections only). The service runs through docker, runs inference on CPU and receives image paths through an HTTP API.

- [Introduction](introduction.md) covers prerequisites and the first deployment.
- [Overview](overview/index.md) describes the HTTP API, model tracks, and workflows for configuring and operating the service.
- [Developer guide](developer/index.md) covers local development, the architecture, and extending the package.
