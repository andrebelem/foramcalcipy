"""ForamCalcipy: estimate planktonic foraminiferal calcification depth.

Importing this package performs no scientific I/O or computation (no
NetCDF/CSV reads, no pandas/xarray objects built, no network access). The equation catalog (loader, lookup,
evaluator), the runtime-dataset/environmental-profile query layer, the
row-level calcification-depth estimation pipeline, and tabular batch
processing (`foramcalcipy.batch`) are implemented. Since
v0.3.0 the default environment is the native GISS/WOA23/ETOPO source and the
default inversion is the depth-ordered one; the v0.2.1 behaviour is requested
explicitly (``environment="hybrid_v0.2.1", inversion_method="legacy"``).
Environmental data are installed with ``foramcalcipy-data install``.
"""

from __future__ import annotations

from foramcalcipy.batch import (
    BatchValidationResult,
    KwargsParseError,
    RowIssue,
    estimate_batch,
    parse_calcipy_kwargs,
    read_input_excel,
    validate_batch_input,
    write_output_excel,
)
from foramcalcipy.compare import ComparisonResult, EquationOutcome, compare_equations
from foramcalcipy.core import (
    CalcificationDepthResult,
    PredictedProfile,
    estimate_calcification_depth,
)
from foramcalcipy.data import (
    CoordinateError,
    EnvironmentalProfile,
    RuntimeDatasetError,
    BathymetryRecord,
    CandidateRecord,
    SourceRecord,
    get_environmental_profile,
    load_runtime_dataset,
)
from foramcalcipy.environment import (
    DEFAULT_ENVIRONMENT,
    ENV_HYBRID,
    ENV_NATIVE,
    EnvironmentSource,
    EtopoBathymetry,
    HybridRuntimeSource,
    NativeGridSource,
    GissProduct,
    TemperatureProduct,
    VSMOW_TO_VPDB_OFFSET,
    default_giss_path,
    default_environment,
    native_product_available,
)
from foramcalcipy import datasets
from foramcalcipy import mgca
from foramcalcipy.equations import (
    CatalogError,
    EquationNotFoundError,
    EquationPrediction,
    EquationRecord,
    InvalidEquationError,
    create_equation,
    equations_from_json,
    equations_to_json,
    get_equation,
    load_equation_catalog,
    predict_d18o,
)

__all__ = [
    "BatchValidationResult",
    "DEFAULT_ENVIRONMENT",
    "datasets",
    "ENV_HYBRID",
    "ENV_NATIVE",
    "EnvironmentSource",
    "EtopoBathymetry",
    "HybridRuntimeSource",
    "NativeGridSource",
    "BathymetryRecord",
    "CandidateRecord",
    "SourceRecord",
    "GissProduct",
    "TemperatureProduct",
    "VSMOW_TO_VPDB_OFFSET",
    "default_giss_path",
    "default_environment",
    "native_product_available",
    "CalcificationDepthResult",
    "CatalogError",
    "ComparisonResult",
    "CoordinateError",
    "EnvironmentalProfile",
    "EquationNotFoundError",
    "EquationOutcome",
    "EquationPrediction",
    "EquationRecord",
    "InvalidEquationError",
    "KwargsParseError",
    "PredictedProfile",
    "RowIssue",
    "RuntimeDatasetError",
    "compare_equations",
    "create_equation",
    "equations_from_json",
    "equations_to_json",
    "estimate_batch",
    "estimate_calcification_depth",
    "get_equation",
    "get_environmental_profile",
    "load_equation_catalog",
    "load_runtime_dataset",
    "parse_calcipy_kwargs",
    "predict_d18o",
    "read_input_excel",
    "validate_batch_input",
    "write_output_excel",
]

__version__ = "1.0.0"
