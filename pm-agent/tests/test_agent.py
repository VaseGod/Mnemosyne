"""
Tests for the Orchestration layer (execution sandbox).
"""

import pytest
from orchestration.execution_env import execute_code, SandboxResult


class TestSandboxExecution:
    def test_simple_code(self):
        result = execute_code("_result_ = 2 + 2")
        assert result.success
        assert result.result == 4

    def test_stdout_capture(self):
        result = execute_code('print("hello world")')
        assert result.success
        assert "hello world" in result.stdout

    def test_blocked_import(self):
        result = execute_code("import subprocess")
        assert not result.success
        assert "not allowed" in result.error

    def test_allowed_import(self):
        result = execute_code("import math; _result_ = math.factorial(5)")
        assert result.success
        assert result.result == 120

    def test_timeout(self):
        result = execute_code("while True: pass", timeout=1)
        assert not result.success
        assert "timed out" in result.error.lower() or "Timeout" in result.error

    def test_exception_handling(self):
        result = execute_code("raise ValueError('test error')")
        assert not result.success
        assert "ValueError" in result.error

    def test_blocked_eval(self):
        result = execute_code("eval('1+1')")
        # eval is removed from the sandbox builtins
        assert not result.success

    def test_extra_globals(self):
        result = execute_code(
            "_result_ = custom_value * 2",
            extra_globals={"custom_value": 21},
        )
        assert result.success
        assert result.result == 42
