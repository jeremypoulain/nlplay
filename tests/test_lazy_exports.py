import importlib
import subprocess
import sys

import pytest

PACKAGES = [
    "nlplay.data",
    "nlplay.features",
    "nlplay.models.pytorch",
    "nlplay.models.pytorch.classifiers",
    "nlplay.models.sklearn.classifiers",
]


@pytest.mark.parametrize("package", PACKAGES)
def test_every_export_resolves_to_its_module_object(package):
    module = importlib.import_module(package)
    assert module.__all__ and set(module.__all__) <= set(dir(module))
    for name in module.__all__:
        value = getattr(module, name)
        assert getattr(importlib.import_module(value.__module__), name) is value
    with pytest.raises(AttributeError, match="no attribute"):
        getattr(module, "NotExported")


def test_importing_the_packages_does_not_import_their_modules():
    # A fresh interpreter: the test process has already imported most modules
    code = (
        "import sys; " + "; ".join(f"import {package}" for package in PACKAGES) + "; "
        "print(sorted(m for m in ('torch', 'transformers', 'nlplay.models.pytorch.trainer', "
        "'nlplay.data.cache') if m in sys.modules))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"
