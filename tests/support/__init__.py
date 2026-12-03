"""Helper classes, strategies and constants behind the fixtures of `tests/conftest.py`.

Tests receive the helpers through those fixtures and import from here only what they need at
collection time (e.g. in decorators).
"""

import pytest

# pytest rewrites asserts only in test modules and conftest files unless told otherwise;
# this package is always imported before its submodules, so registering here is early enough
pytest.register_assert_rewrite("tests.support.payload_checks")
