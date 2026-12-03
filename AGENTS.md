# Sentinel Rat ML Pipeline

A FastAPI microservice that detects animals in camera-trap images and classifies detected animal crops by species. Inference runs on CPU.

## Tech stack

- Python 3.13 or later
- FastAPI and Uvicorn for the HTTP service
- Pydantic and pydantic-settings for schemas and settings
- ONNX Runtime for CPU inference with custom detector and classifier bundles
- PyTorch for other backends and torchvision v2 for image preprocessing
- Ultralytics YOLO and SpeciesNet for detection and classification
- Hugging Face Hub for downloading model weights and PyYAML for model configuration
- uv for dependency management and Hatchling for packaging
- pytest, pytest-cov, and Hypothesis for testing, coverage, and property-based testing
- import-linter for enforcing the layer contracts
- Docker for container builds

## Structure

- `src/ml_pipeline/` contains the application and service entry point in `main.py`.
- `src/ml_pipeline/api/` contains the FastAPI routes.
- `src/ml_pipeline/backends/` contains the detector and classifier implementations (YOLO, SpeciesNet, ONNX), and `src/ml_pipeline/registry.py` the table of model types.
- `src/ml_pipeline/analysis/` contains the analysis pipeline (detect, crop, classify), image loading and the `/analyze` response schemas.
- `src/ml_pipeline/session/` contains the session of running models, its config sources and the session response schemas.
- `src/ml_pipeline/core/` contains shared types (including the validated `Taxonomy`), the detector and classifier abstractions, the model config bases and config file reading, model types, the input image check, torchvision transforms, model weights, errors, Hugging Face Hub download and taxonomy rollup.
- `configs/` contains baseline SpeciesNet detector and classifier YAML configs.
- `tests/` contains unit, property-based, and integration tests. Shared fixtures live in `tests/conftest.py`; the helper classes and strategies behind them live in `tests/support/`. The test-only fake backend lives in `tests/support/tiny_models.py`.
- `pyproject.toml` defines project metadata and dependencies.
- `Dockerfile` builds the container, installing the runtime dependencies declared in `pyproject.toml`.

## Usage

From the repository root, set up the development environment with `uv sync --extra dev`.

Start the service with the baseline model configs:

```bash
DETECTOR_CONFIG=configs/speciesnet_detector.yaml \
CLASSIFIER_CONFIG=configs/speciesnet_classifier.yaml \
uv run python -m ml_pipeline.main
```

Check both line and branch coverage:

- Line coverage uses `uv run pytest --cov=ml_pipeline --cov-report=term-missing`.
- Branch coverage uses `uv run pytest --cov=ml_pipeline --cov-report=term-missing --cov-branch`.

Check the layer contracts with `pre-commit run import-linter --all-files`.

The YOLO tests download small pretrained weights on first use. To include real SpeciesNet inference tests, run `RUN_SPECIESNET_INTEGRATION=1 uv run --extra dev pytest`.

The end-to-end tests of the Docker image (`tests/e2e/`) run with `RUN_E2E=1 uv run --extra dev pytest tests/e2e`.

## Restrictions

- do not commit anything to git unless told so explicitly
- never add AI attribution to commits or pull requests: no `Co-Authored-By` trailers, "Generated with" lines or AI author names. Everything in the repository is under the human's name only
- never commit secrets into git, e.g., API keys
- never edit code without asking first and giving a clear step-by-step plan first
- never modify the data in the ./datasets directory unless explicitly told to do so. It contains the data of the project in various stages or. processing and must hence be held sacred! If told to modify it, raise the concern that this is normally forbidden first, plan out a step-by-step workflow and ask for explicit permission to execute it first.
- config files are treated as ephemeral and do not need tests

## Role separation

The main agent acts as an orchestrator, not an implementer.

- Delegate implementation, testing and refactoring.
- Delegate verification to independent reviewers.
- Retain responsibility for architectural coherence.
- Resolve conflicts between subagents.
- Escalate specification ambiguities and consequential
  architectural decisions to the human.
- Do not make unapproved changes to the specification.
- Require concise, evidence-based subagent reports.

## Subagent briefs

A subagent starts with an empty context, and every file it reads is paid again on each of its later tool calls. Briefs are therefore narrow:

- **Excerpts over reading lists.** Paste the code under change and the spec rules that apply; name exact `file:line` locations for everything else (tests to turn green, doc passages to edit). Point to a whole file only when the step needs all of it.
- **Scope.** Name the files the subagent may change, and what is out of scope (e.g. other uncommitted work in the tree).
- **Proportional checks.** A red-phase soundness check against a throwaway reference implementation is only for new behaviour whose red reason the failure message does not already show.
- **Model.** Implementation runs on the `implementer` subagent, which uses the cheaper model tier; the orchestrator picks a stronger model only when a step needs it.
- **Reports.** A few lines per item, plus the commands and counts.

## Workflow

When implementing features, work like this:

- use the test driven development paradigm
- after the user gives you the requirements, use the following process when tasked with implementation:
    1) plan: Write a plan for implementation including the test list and -functionality (one line per behaviour, Hypothesis candidates marked). Ask the human to approve plan and test list in one stop.
    2) tests: the implementer subagent writes the approved test list and confirms it is red for the right reason (missing code, not test bugs).
    3) implementation: the implementer subagent writes the minimal code that turns the tests green: only what the plan and tests require, no speculative helpers or compatibility shims.
    4) review: the reviewer subagent reviews tests and implementation together, at most 2 rounds. Blockers and should-fix findings are fixed and re-reviewed; nits are fixed by the implementer subagent without another round.
    5) refactor: run the refactorer subagent only when the review flags unneeded complexity; its result gets one review round.
    6) final human review, iterate until the human approves
- the human sees the tests again only with the final result, unless writing or reviewing them raises a specification question
- subagents run the test suite in the foreground and once at the end of their step (targeted test files while iterating are fine); they report the commands and counts

## Coding guidelines

- Adhere to SOLID principles

  - single responsibility principle: One code unit (function, class, module) should have one single purpose
  - open-closed principle: Code should be open to extension, but closed to modification, i.e., we should not have to modify existing code extensively to extend the functionality of the system
  - liskov substitution: derived- or child classes must be able to replace their parent classes, i.e., child classes should extend the parent classes without breaking the behavioral contract
  - interface segregation: A client should not be forced to depend on parts of an interface that is not relevant to it
  - dependency inversion: Higher-level elements of the code should not depend on lower-level elements of the code, both should depend on abstractions that define behavior, not restrict implementation.

- Use the DRY principle. Avoid repetition.
- Use the KISS principle. Avoid complexity and complicated structures wherever possible, keep things simple.
- keep control flow and data flow as flat as possible. Go with the minimum amount of hierarchical depth that solves the problem at hand.
- avoid module-level variables
- use classes as soon as data and functions work together to create a functionality
- avoid deeply nested branching
- branches should be self-explanatory
- make branches explicit. Do not rely on handling a case by leaving it as the last one that's missing, rather use explicit if-elif-else blocks
- when writing tests, test behavior and state, not it's implementation details
- keep the hot path of a function clean: configuration, parameter handling and preparation should happen on as high a level as possible
- handle edge cases explicitly. Do not rely on silent defaults that can alter behavior without the user knowing
- exceptions should be handled explicitly and early when they are expected or anticipated. In cases where unexpected/unanticipated things happen, make them bubble up to the highest level and handle them there:

```python
try:
    func()
except AnticipatedException1 as e1:  # might happen and we know what to do
    handle_e1()
except AnticipatedException2 as e2:  # might happen and we know what to do
    handle_e2()
except Exception as e:  # unknown exception branch for unexpected stuff
    raise SpecificErrorForThisCase("Specific message here")
```

- no changes to the code are made without a corresponding test of the new or changed funcationality
- property-based testing is a first-class test system
- all public methods and classes should have google style docstrings
- all private methods or classes should have at least freeform docstrings
- code should have explanatory comments that explains decisions taken where multiple alternatives would be possible or where a certain algorithm to solve a problem is first introduced
- adhere to clean code principles with practical application of the principles of "Clean Code" by Robert C. Martin, and "Refactoring" by Martin Fowler, but with relaxed rules on naming conventions and function length. The code should be readable and understandable, but not necessarily follow strict naming conventions or have very short functions. The focus is on clarity and maintainability rather than strict adherence to style guides.