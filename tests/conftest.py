"""Slow tests rebuild data. Every test that uses one of these data-building fixtures is marked `slow` here, so a new test using one is covered.

  pytest -m "not slow"     after a small change, plus any slow test the change affects
  pytest                   the full suite, before activating a new stage whose full suite has not already passed
"""
import pytest

SLOW_FIXTURES = {("test_stage12a", "built"), ("test_stage6", "small"), ("test_stage6c", "small")}


def pytest_collection_modifyitems(items):
    for item in items:
        if any((item.module.__name__.split(".")[-1], name) in SLOW_FIXTURES for name in item.fixturenames):
            item.add_marker(pytest.mark.slow)
