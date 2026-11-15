"""Import the archived FP32 bundle from its human-readable directory name.

The on-disk directory is intentionally `non-quantized-golden`; Python package
identifiers cannot contain hyphens. This module provides a stable import alias
without changing any of the archived, checksum-covered files.
"""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys

BUNDLE = Path(__file__).resolve().parent / "non-quantized-golden"
PACKAGE = "fp32_golden"
if PACKAGE not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        PACKAGE, BUNDLE / "__init__.py", submodule_search_locations=[str(BUNDLE)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load archived FP32 bundle from {BUNDLE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)

infer = importlib.import_module(f"{PACKAGE}.infer")
model = importlib.import_module(f"{PACKAGE}.model")
verification = importlib.import_module(f"{PACKAGE}.verify")
load_bundle = infer.load_bundle
preprocess = infer.preprocess
predict = infer.predict
LeadIITradeoffCNN = model.LeadIITradeoffCNN
verify = verification.verify
