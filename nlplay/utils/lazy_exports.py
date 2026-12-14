"""Lazy re-exports of the public classes of a package, imported from their module on first access."""

import importlib
import sys


def lazy_exports(package: str, exports: dict[str, str]):
    """
    Module-level __all__, __getattr__ and __dir__ for a package re-exporting names of its submodules:
    ``__all__, __getattr__, __dir__ = lazy_exports(__name__, {"TextCNN": ".textcnn"})``.

    A name is imported from its module (relative to the package) on first access only, so that importing the
    package does not import PyTorch, transformers or the optional extras its modules need.
    """

    def __getattr__(name):
        module_name = exports.get(name)
        if module_name is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(importlib.import_module(module_name, package), name)
        setattr(sys.modules[package], name, value)  # later accesses skip __getattr__
        return value

    def __dir__():
        return sorted(set(vars(sys.modules[package])) | set(exports))

    return sorted(exports), __getattr__, __dir__
