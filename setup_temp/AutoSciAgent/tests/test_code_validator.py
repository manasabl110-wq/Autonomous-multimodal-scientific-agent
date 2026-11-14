"""Unit tests for the static validator (no Docker needed)."""

import pytest

from autosci.code_execution.code_validator import CodeValidator

MARKER_LINE = 'print("__AUTOSCI_RESULT__" + json.dumps({"p_value": 0.01}))'

VALID_CODE = f"""import json
import numpy as np
from scipy import stats

np.random.seed(0)
a = np.random.normal(size=50)
b = np.random.normal(size=50)
t, p = stats.ttest_ind(a, b)
print("__AUTOSCI_RESULT__" + json.dumps({{"p_value": float(p)}}))
"""


@pytest.fixture
def validator():
    return CodeValidator()


def test_valid_code_passes(validator):
    report = validator.validate(VALID_CODE)
    assert report.is_valid, report.summary()


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os",
        "import subprocess",
        "from socket import socket",
        "import requests",
        "eval('1+1')",
        "exec('x = 1')",
        "f = open",
        "data = open('secret.txt').read()",
        "import pandas as pd\npd.read_csv('x.csv')",
        "import numpy as np\nnp.load('x.npy')",
        "x = ().__class__.__bases__",
        "y = __builtins__",
        "z = getattr(object, 'x')",
        "from . import something",
    ],
)
def test_dangerous_code_is_rejected(validator, bad_code):
    code = f"import json\n{bad_code}\n{MARKER_LINE}"
    report = validator.validate(code)
    assert not report.is_valid, f"Should have been rejected: {bad_code!r}"


def test_syntax_error_is_reported_with_line(validator):
    report = validator.validate("def broken(:\n    pass")
    assert not report.is_valid
    assert report.errors[0].lineno is not None


def test_empty_code_is_rejected(validator):
    assert not validator.validate("   \n").is_valid


def test_missing_result_line_is_rejected(validator):
    report = validator.validate("import numpy as np\nx = np.arange(3)")
    assert not report.is_valid
    assert "__AUTOSCI_RESULT__" in report.summary()


def test_infinite_loop_is_only_a_warning(validator):
    code = f"import json\nwhile True:\n    pass\n{MARKER_LINE}"
    report = validator.validate(code)
    assert report.is_valid
    assert report.warnings
