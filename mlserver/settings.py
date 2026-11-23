import importlib
import importlib.util
import inspect
import json
import logging
import os
import re
import sys
import uuid
import warnings
from contextlib import contextmanager
from functools import lru_cache

from typing import (
    Any,
    ClassVar,
    Literal,
    no_type_check,
    TYPE_CHECKING,
)
from typing_extensions import Self
from pydantic import (
    ImportString,
    Field,
    AliasChoices,
    field_validator,
    ValidationError,
)
from pydantic import model_validator
from pydantic._internal._validators import import_string
import pydantic_settings
from pydantic_settings import SettingsConfigDict

from .version import __version__
from .types import MetadataTensor

ENV_FILE_SETTINGS = ".env"
ENV_PREFIX_SETTINGS = "MLSERVER_"
ENV_PREFIX_MODEL_SETTINGS = "MLSERVER_MODEL_"

DEFAULT_PARALLEL_WORKERS = 1
DEFAULT_MODEL_OPERATION_TIMEOUT = 60
DEFAULT_WORKER_START_TIMEOUT = 300

DEFAULT_ENVIRONMENTS_DIR = os.path.join(os.getcwd(), ".envs")
DEFAULT_METRICS_DIR = os.path.join(os.getcwd(), ".metrics")
TRUSTED_RUNTIMES_ARTIFACT_PATH = "/etc/mlserver/trusted-runtimes.json"
# Canonical runtime import-path regex used by runtime and CLI validation.
# Require explicit dotted paths (`module.ClassName`) and disallow leading
# underscores on each segment to keep runtime declarations explicit.
# Hyphens are allowed in module segments but NOT in the final class-name
# segment (which must be a valid Python identifier).
RUNTIME_IMPORT_PATH_PATTERN = re.compile(
    r"^[A-Za-z][A-Za-z0-9_-]*(\.[A-Za-z][A-Za-z0-9_-]*)*\.[A-Za-z][A-Za-z0-9_]*$"
)

logger = logging.getLogger(__name__)


def is_valid_runtime_import_path(value: object) -> bool:
    if not isinstance(value, str) or not RUNTIME_IMPORT_PATH_PATTERN.fullmatch(value):
        return False
    _, _, attr = value.rpartition(".")
    return attr[:1].isupper()


ALLOWED_MODEL_IMPLEMENTATIONS = {
    "mlserver_sklearn.SKLearnModel",
    "mlserver_xgboost.XGBoostModel",
    "mlserver_lightgbm.LightGBMModel",
    "mlserver_onnx.OnnxModel",
}


_BUILTIN_RUNTIME_IMPORT_PATH_ALIASES = {
    "mlserver_sklearn.sklearn.SKLearnModel": "mlserver_sklearn.SKLearnModel",
    "mlserver_xgboost.xgboost.XGBoostModel": "mlserver_xgboost.XGBoostModel",
    "mlserver_lightgbm.lightgbm.LightGBMModel": "mlserver_lightgbm.LightGBMModel",
    "mlserver_onnx.onnx.OnnxModel": "mlserver_onnx.OnnxModel",
}


def _is_missing_or_empty_field_error(exc: ValidationError, field: str) -> bool:
    """Return whether a field error represents a missing or empty value."""
    return any(
        error.get("loc") == (field,)
        and (error.get("type") == "missing" or error.get("input") == "")
        for error in exc.errors()
    )


def canonicalize_runtime_import_path(import_path: str) -> str:
    return _BUILTIN_RUNTIME_IMPORT_PATH_ALIASES.get(import_path, import_path)


def log_runtime_security_mode() -> None:
    """Log the runtime security mode at server startup."""
    allowed = _load_image_baked_allowed_model_implementations(
        _get_trusted_runtimes_artifact_path()
    )

    # Development mode: no trusted runtimes allowlist file exists
    if allowed is None:
        logger.info(
            "Runtime security: DEVELOPMENT - all model implementations "
            "allowed (no trusted runtimes allowlist file found)"
        )
        return

    # Production mode: trusted runtimes allowlist file exists
    logger.info(
        "Runtime security: PRODUCTION - %d model implementations allowed "
        "from trusted runtimes allowlist file: %s",
        len(allowed),
        sorted(allowed),
    )

    if not allowed:
        logger.warning(
            "Trusted runtimes allowlist file exists but is empty - "
            "no models can be loaded! Either add model implementation "
            "entries or remove the file for development mode."
        )


def clear_trusted_runtime_caches() -> None:
    """Clear trusted runtimes allowlist cache.

    Useful for tests or runtime reconfiguration where trusted runtime sources
    may change during process lifetime.
    """
    _load_image_baked_allowed_model_implementations.cache_clear()


def _assert_trusted_runtime_import_path(import_path: str) -> None:
    if not is_valid_runtime_import_path(import_path):
        raise ValueError("Model implementation has an invalid import path.")

    allowed = _load_image_baked_allowed_model_implementations(
        _get_trusted_runtimes_artifact_path()
    )

    # If allowlist file does not exist, allow any runtime (development mode)
    if allowed is None:
        logger.debug(
            "No trusted runtimes allowlist configured - "
            "allowing model implementation %s",
            import_path,
        )
        return

    # If trusted runtimes allowlist file does exist, enforce allowlist (production mode)
    if import_path not in allowed:
        logger.warning(
            "Rejected untrusted model implementation %r.",
            import_path,
        )
        raise ValueError(
            f"Model implementation {import_path!r} is not included in the "
            "trusted runtimes allowlist configuration."
        )


# Conditionally imported due to cyclic dependencies
if TYPE_CHECKING:
    from ..model import MLModel


@contextmanager
def _extra_sys_path(extra_path: str):
    """Context manager to temporarily add a path to sys.path for dynamic imports.

    This is used in development mode to allow loading custom runtimes from
    model folders without requiring them to be installed packages.
    """
    sys.path.insert(0, extra_path)
    try:
        yield
    finally:
        try:
            sys.path.remove(extra_path)
        except ValueError:
            pass


def _spec_resolves_inside_folder(spec: Any, folder: str) -> bool:
    """Whether a finder spec resolves inside the model's folder: a
    regular module or package by its origin, a namespace package by
    its search locations."""
    if spec is None:
        return False
    if spec.origin is not None:
        return os.path.realpath(spec.origin).startswith(folder + os.sep)
    for location in spec.submodule_search_locations or []:
        if os.path.realpath(str(location)).startswith(folder + os.sep):
            return True
    return False


def _find_spec_in_folder(
    module_path: str, folder: str
) -> "importlib.machinery.ModuleSpec | None":
    """Resolve a (possibly dotted) module path against a folder.

    Each component after the first resolves within its parent
    package's search locations: PathFinder cannot resolve a dotted
    name against an arbitrary path (it needs the parent's __path__
    from sys.modules), so the walk supplies it from the spec found
    so far.
    """
    parts = module_path.split(".")
    spec = importlib.machinery.PathFinder.find_spec(parts[0], [folder])
    for part in parts[1:]:
        if spec is None:
            return None
        search = list(spec.submodule_search_locations or [])
        if not search:
            return None
        spec = importlib.machinery.PathFinder.find_spec(part, search)
    return spec


def _evict_module_subtree(top_level: str) -> dict:
    """Remove a top-level name and every cached module below it,
    returning the evicted entries (a failed replacement import
    restores them).

    A dotted leaf resolves through its cached parent package's
    ``__path__``: evicting only the leaf would re-import it from the
    other folder's package. The whole subtree must go.
    """
    prefix = top_level + "."
    evicted = {}
    for name in [n for n in sys.modules if n == top_level or n.startswith(prefix)]:
        evicted[name] = sys.modules.pop(name)
    return evicted


def _import_folder_subtree(
    module_path: str, top_level: str, import_path: "str | None" = None
) -> "Any | None":
    """Evict the cached subtree, import the folder-local module, and
    commit the cache replacement only when the FULL implementation
    path resolves — returning the resolved runtime so the caller can
    use it directly (a second lookup outside the rollback could
    observe a different, lazier module state than the one that
    committed the swap). On failure — the import raising, OR the
    module importing cleanly but not exporting the requested class —
    remove the attempt's OWN partial cache before restoring the
    saved entries: a failed replacement may have imported helpers of
    its own before failing, and leaving them cached would mix the
    failed replacement's code into the restored package (a later
    import through it could resolve the failed folder's helper). The
    runtime the replacement displaced keeps working either way."""
    evicted = _evict_module_subtree(top_level)
    try:
        importlib.import_module(module_path)
        if import_path is not None:
            # A module that imports cleanly but does not carry a
            # USABLE runtime is a failed replacement, not a committed
            # one: without this check the displaced shared runtime
            # would be gone from the cache and the model initialiser
            # would fail on an object it can never use. The resolved
            # object must be callable (a class or a factory); the
            # check runs inside the rollback block, keeping the
            # single lookup.
            runtime = import_string(import_path)
            if not callable(runtime):
                raise TypeError(
                    f"runtime import path '{import_path}' resolved to a "
                    f"non-callable object ({type(runtime).__name__})"
                )
            return runtime
        return None
    except Exception:
        _evict_module_subtree(top_level)
        sys.modules.update(evicted)
        raise


def _reload_module(import_path: str, model_folder: str | None = None) -> "Any | None":
    """Reload a module to ensure fresh import in dynamic loading scenarios.

    Returns the resolved runtime when the folder-local path already
    resolved it (the caller then uses that object directly — one
    lookup per load); None when the caller performs the lookup.

    This is used in development mode when loading runtimes from model
    folders to ensure we get the latest version of the module.

    Only modules that live inside the model's folder are reloaded: those
    hold the user's model code, which may have been edited since the last
    load. Shared or installed modules (a runtime package, a test fixtures
    module) must keep a stable identity — ``importlib.reload`` re-executes
    a module in place, rebinding every class it defines to a fresh object,
    which breaks ``isinstance`` checks and live instances holding the old
    classes across the model lifecycle.
    """
    if not import_path:
        return None

    module_path, _, _ = import_path.rpartition(".")

    if model_folder and "." in module_path:
        # A cached top-level package whose search path belongs to
        # ANOTHER folder can mask this folder's leaf: the import
        # below would raise ModuleNotFoundError before the conflict
        # branch ever runs (the cached parent's __path__ does not
        # carry the leaf). Resolve the full local path BEFORE the
        # first import through that parent; when it resolves, take
        # the eviction path. Genuine errors raised by dependencies
        # inside the selected runtime propagate (the helper restores
        # the previous subtree before re-raising).
        folder = os.path.realpath(model_folder)
        top_level = module_path.partition(".")[0]
        try:
            cached_spec = importlib.util.find_spec(top_level)
        except (ImportError, AttributeError, ValueError):
            cached_spec = None
        if cached_spec is not None and not _spec_resolves_inside_folder(
            cached_spec, folder
        ):
            if _spec_resolves_inside_folder(
                _find_spec_in_folder(module_path, model_folder), folder
            ):
                return _import_folder_subtree(module_path, top_level, import_path)

    module = importlib.import_module(module_path)
    if model_folder:
        source = getattr(module, "__file__", None)
        if source is None:
            # No filesystem location (namespace or builtin module):
            # keep the stable identity.
            return None
        folder = os.path.realpath(model_folder)
        if not os.path.realpath(source).startswith(folder + os.sep):
            # The cached module resolves outside the model's folder.
            # That is either a shared/installed module (keep the
            # stable identity) or ANOTHER model folder's file cached
            # under the same module name — resolve against the
            # current folder to tell them apart: folder-local code
            # must come from THIS folder's file, not the cache.
            # Dotted paths resolve through their TOP-LEVEL package:
            # PathFinder cannot resolve a dotted name against an
            # arbitrary path (it needs the parent package's __path__
            # from sys.modules), and evicting only the leaf would
            # re-import it through the cached parent's __path__ —
            # the OTHER folder's file. Resolve the FULL requested
            # module against the model folder and evict the whole
            # cached subtree.
            top_level = module_path.partition(".")[0]
            spec = _find_spec_in_folder(module_path, model_folder)
            if not _spec_resolves_inside_folder(spec, folder):
                # The requested module does not resolve inside the
                # model's folder: either a shared/installed module,
                # or a local package that does not carry the
                # requested leaf — a folder-local package shadowing
                # the NAME of a shared one that does provide it.
                # Evicting the shared subtree here would break a
                # working import for a local package that cannot
                # serve it. Keep the shared cache.
                return None
            # The full path resolves in this folder: evict the entire
            # cached subtree so the import below resolves this
            # folder's code (a plain reload would re-execute the
            # other file). The fresh import already executes this
            # folder's file — reload would run it a second time
            # (module-level side effects double-fire), so return with
            # the fresh entry. A replacement import that fails
            # restores the previous subtree (and removes its own
            # partial cache) through the shared helper.
            return _import_folder_subtree(module_path, top_level, import_path)
    importlib.reload(module)
    return None


def _get_import_path(klass: type[Any]):
    import_path = f"{klass.__module__}.{klass.__name__}"
    return canonicalize_runtime_import_path(import_path)


def _get_trusted_runtimes_artifact_path() -> str:
    return TRUSTED_RUNTIMES_ARTIFACT_PATH


@lru_cache(maxsize=32)
def _load_image_baked_allowed_model_implementations(
    artifact_path: str,
) -> frozenset[str] | None:
    if not os.path.lexists(artifact_path):
        return None
    if not os.path.isfile(artifact_path):
        raise ValueError(
            f"Trusted runtimes artifact {artifact_path!r} must be a regular file."
        )

    try:
        with open(artifact_path, "r", encoding="utf-8") as f:
            runtimes = json.load(f)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Trusted runtimes artifact {artifact_path!r} could not be loaded."
        ) from exc

    if not isinstance(runtimes, list):
        raise ValueError(
            "Trusted runtimes artifact must be a JSON list of import paths."
        )

    allowed = set()
    for runtime in runtimes:
        if not isinstance(runtime, str) or runtime != runtime.strip():
            raise ValueError(
                "Trusted runtimes artifact contains an invalid runtime import path."
            )
        runtime = canonicalize_runtime_import_path(runtime)
        if not is_valid_runtime_import_path(runtime):
            raise ValueError(
                "Trusted runtimes artifact contains an invalid runtime import path."
            )
        allowed.add(runtime)

    return frozenset(allowed)


class BaseSettings(pydantic_settings.BaseSettings):
    @no_type_check
    def __setattr__(self, name, value):
        """
        Patch __setattr__ to be able to use property setters.
        From:
            https://github.com/pydantic/pydantic/issues/1577#issuecomment-790506164
        """
        try:
            super().__setattr__(name, value)
        except ValueError as e:
            setters = inspect.getmembers(
                self.__class__,
                predicate=lambda x: isinstance(x, property) and x.fset is not None,
            )
            for setter_name, func in setters:
                if setter_name == name:
                    object.__setattr__(self, name, value)
                    break
            else:
                raise e

    def dict(self, by_alias=True, exclude_unset=True, exclude_none=True, **kwargs):
        """
        Ensure that aliases are used, and that unset / none fields are ignored.
        """
        return super().dict(
            by_alias=by_alias,
            exclude_unset=exclude_unset,
            exclude_none=exclude_none,
            **kwargs,
        )

    def json(self, by_alias=True, exclude_unset=True, exclude_none=True, **kwargs):
        """
        Ensure that aliases are used, and that unset / none fields are ignored.
        """
        return super().json(
            by_alias=by_alias,
            exclude_unset=exclude_unset,
            exclude_none=exclude_none,
            **kwargs,
        )


class CORSSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE_SETTINGS,
        env_prefix=ENV_PREFIX_SETTINGS,
        # > For compatibility with pydantic 1.x BaseSettings you
        # > should use extra=ignore: [1]
        #
        # [1] https://docs.pydantic.dev/2.7/concepts/pydantic_settings/#dotenv-env-support  # noqa: E501
        extra="ignore",
    )

    allow_origins: list[str] | None = []
    """
    A list of origins that should be permitted to make
    cross-origin requests. E.g. ['https://example.org', 'https://www.example.org'].
    Specify explicit origins; the wildcard ['*'] is not allowed.
    """

    allow_credentials: bool | None = False
    """Indicate that cookies should be supported for cross-origin requests"""

    allow_methods: list[str] | None = ["GET"]
    """A list of HTTP methods that should be allowed for cross-origin requests"""

    allow_headers: list[str] | None = []
    """A list of HTTP request headers that should be supported for
    cross-origin requests"""

    expose_headers: list[str] | None = []
    """Indicate any response headers that should be made accessible to the browser"""

    max_age: int | None = 600
    """Sets a maximum time in seconds for browsers to cache CORS responses"""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        protected_namespaces=(),
        env_file=ENV_FILE_SETTINGS,
        env_prefix=ENV_PREFIX_SETTINGS,
        # > For compatibility with pydantic 1.x BaseSettings you
        # > should use extra=ignore: [1]
        #
        # [1] https://docs.pydantic.dev/2.7/concepts/pydantic_settings/#dotenv-env-support  # noqa: E501
        extra="ignore",
    )

    debug: bool = False
    """
    Enable debug mode.  When True, the application log level is set to DEBUG,
    the FastAPI inference and metrics servers run in debug mode, and
    health-check endpoints are included in access logs.
    Use ``access_log`` to control REST / gRPC request logging.

    If a ``logging_settings`` file/dict is also provided, it takes final
    precedence over the level set by ``debug``.
    """

    parallel_workers: int = DEFAULT_PARALLEL_WORKERS
    """When parallel inference is enabled, number of workers to run inference
    across."""

    frontend_workers: int = Field(default=0, ge=0, le=64)
    """Number of frontend processes serving REST and gRPC traffic.

    0 (the default) runs a single direct server process with no
    supervisor. Any value >= 1 spawns that many frontend processes
    under a supervisor, each running the full server stack (REST +
    gRPC) on the same ports (SO_REUSEPORT), with the inference pool
    workers shared across all frontends via the ZeroMQ transport.
    The scale reads like ``parallel_workers``: 0 bypasses the
    mechanism, N runs N instances of it.
    Any value >= 1 requires ``parallel_inference_transport="zmq"``
    and ``parallel_workers >= 1``. Default 0 keeps the single-process
    behaviour exactly as before.
    """

    parallel_inference_transport: Literal["queue", "zmq"] = "queue"
    """Inference IPC transport; ZeroMQ ships as a direct dependency.

    Model-control messages retain multiprocessing queues in either mode.
    """

    parallel_workers_timeout: int = 5
    """Grace timeout to wait until the workers shut down when stopping MLServer."""

    frontend_max_restarts: int = Field(default=5, ge=0)
    """Maximum restarts per frontend process before giving up.

    A frontend that dies more times than this is left down; the
    remaining frontends keep serving. Restart attempts use exponential
    backoff (1s doubling to 16s).
    """

    rest_json_compact_floats: bool = False
    """Opt-in: render FP32 tensor data on REST JSON with the shortest
    float32 round-trip representation instead of the widened float64
    text. Responses become ~50% smaller (and slightly faster to
    serialize) with identical float32 VALUES, but the JSON text
    differs from the default widened form — enable only if consumers
    compare parsed values, not response text. Default False keeps the
    wire byte-identical to the list-based pipeline."""

    parallel_routing_rotation: float = Field(default=1.0, ge=0)
    """Seconds between rotations of model-affine worker routing.

    Batched models (``max_batch_size > 1`` and ``max_batch_time > 0``)
    route all requests for a model to a single worker so its batcher
    sees the full traffic rate; the assignment rotates across workers
    over time to preserve execution spread. Models without batching
    keep round-robin routing. Set to 0 to pin assignments statically.
    Keep this at least a few times larger than ``max_batch_time`` so
    batch windows are not fragmented across rotation boundaries.
    """

    model_operation_timeout: float = Field(
        default=DEFAULT_MODEL_OPERATION_TIMEOUT, gt=0
    )
    """Maximum time in seconds for an accepted model lifecycle operation.

    The timeout starts after the operation's top-level lock is acquired.
    """

    worker_start_timeout: float = Field(default=DEFAULT_WORKER_START_TIMEOUT, gt=0)
    """Maximum time in seconds to initialize a worker and replay model state."""

    inference_timeout: float | None = Field(default=None, gt=0)
    """Maximum time in seconds to wait for a single inference response.

    A worker reply dropped in flight (e.g. a send to a frontend that
    stopped receiving, dropped after its send deadline) would otherwise
    leave the request pending forever with no server-side signal.
    ``None`` (the default) preserves the historical unbounded wait,
    matching unbounded model execution times.
    """

    environments_dir: str = DEFAULT_ENVIRONMENTS_DIR
    """
    Directory used to store custom environments.
    By default, the `.envs` folder of the current working directory will be
    used.
    """

    # Custom model repository class implementation
    model_repository_implementation: ImportString | None = None
    """*Python path* to the inference runtime to model repository (e.g.
    ``mlserver.repository.repository.SchemalessModelRepository``)."""

    # Model repository settings
    model_repository_root: str = "."
    """Root of the model repository, where we will search for models."""

    # Model Repository parameters are meant to be set directly by the MLServer runtime.
    model_repository_implementation_args: dict = {}
    """Extra parameters for model repository."""

    load_models_at_startup: bool = True
    """
    Flag to load all available models from the model repository automatically
    at startup. Only the `mlserver start` command reads this flag.
    `MLServer.start()` loads just the models passed to it, whatever this is set
    to.

    If False, `mlserver start` starts the server with an empty model registry,
    and models can be loaded later through the model repository API. While the
    registry is empty, readiness follows `empty_registry_readiness`.
    """

    empty_registry_readiness: bool = True
    """
    Flag to control readiness check behavior when no models are loaded.
    If True (default), the server reports ready when the model registry is empty.
    If False, the server reports not ready when the model registry is empty.

    Set this to False to require that models are present, e.g. when they are
    expected to be loaded at startup. While the registry is empty, orchestrators
    that use the readiness check (e.g. a Kubernetes Service) stop routing traffic
    to the server, so models cannot be loaded into it through that route. Keep
    this True to load models dynamically into an empty server.

    Note: This flag applies in both strict and lenient readiness modes, but only
    AFTER server startup completes. During startup, the server always reports not
    ready.
    """

    strict_readiness: bool = True
    """
    Flag to control how model state affects the server readiness check.
    If True (default), the server is ready only if every model in the registry is
    ready, as the V2 inference protocol requires.
    If False, model state is ignored for readiness.

    Set this to False when models are loaded dynamically after startup.
    A new model or model version is not ready while it loads, so with True the
    server is not ready during the load. With False it stays ready, so the
    traffic to the server is not blocked, including requests to
    already loaded models and future model lifecycle operations. This
    deliberately departs from the V2 protocol. Check individual models through
    the model ready endpoint.

    Readiness only gates routing to the server. It does not change which version
    a request without a version resolves to: that is always the default (latest)
    registered version, even while it is still loading.

    An empty registry follows `empty_registry_readiness` in both modes.

    Note: In both modes the server reports not ready until startup completes.
    """

    # Server metadata
    server_name: str = "mlserver"
    """Name of the server."""

    server_version: str = __version__
    """Version of the server."""

    extensions: list[str] = []
    """Server extensions loaded."""

    # HTTP Server settings
    host: str = "0.0.0.0"
    """Host where to listen for connections."""

    http_port: int = 8080
    """Port where to listen for HTTP / REST connections."""

    rest_worker_json: bool = False
    """Parse and encode unary REST inference JSON in parallel model workers.

    Nonparallel models, adaptive batching and other media types retain local
    request preparation. Generate and streaming routes are unchanged.
    """

    rest_binary_tensor: bool = False
    """Accept and serve the KServe v2 binary tensor data extension over REST.

    When enabled, unary REST inference requests carrying the
    Inference-Header-Content-Length header are parsed as a JSON header
    followed by raw binary tensor data. Standard JSON requests are
    unaffected. Generate and streaming routes are unchanged.
    """

    rest_worker_binary: bool = False
    """Process KServe v2 binary tensor REST requests in parallel model workers.

    Requires ``rest_binary_tensor``. Unary binary tensor requests are
    forwarded to workers as raw frames, where the binary header is
    parsed, inference runs and the negotiated response (binary or JSON)
    is encoded — mirroring ``rest_worker_json`` for binary traffic.
    Nonparallel models and adaptive batching retain local frontend
    parsing. Standard JSON requests follow ``rest_worker_json``.
    """

    rest_fast_parse: bool = False
    """Parse unary REST inference JSON with the native span fast path.

    Requires ``rest_worker_json`` and the compiled native parser
    (``mlserver/codecs/fastspan/libfastspan.so``); enabling the flag
    without either is a startup error. Numeric tensor ``data`` arrays
    whose declared datatype is FP32, FP64, INT8-64, UINT8-64 or BOOL
    are parsed by a native C parser directly from the request bytes
    into the target buffer, skipping the intermediate Python list of
    floats. The fast path is a strict subset of the standard path:
    any payload it cannot reproduce exactly (non-numeric datatypes,
    grammar it does not accept, values whose semantics differ) falls
    back to the standard parse, so wire behaviour is unchanged.

    Decoded inputs are NumPy views of the parsed buffer: repeated
    ``decode()`` calls on the same input return views of one buffer,
    so a model that decodes an input, mutates it in place and decodes
    it again observes its own mutation. List-based parsing hands out a
    fresh copy per decode; models that decode each input once (the
    common pattern) are unaffected.
    """

    @model_validator(mode="after")
    def validate_frontend_workers_needs_zmq(self) -> Self:
        # queue transport uses inherited pipe FDs; not shareable across processes
        if self.frontend_workers >= 1 and self.parallel_inference_transport != "zmq":
            raise ValueError(
                f"frontend_workers={self.frontend_workers} requires "
                f'parallel_inference_transport="zmq" (the queue transport '
                "is parent-child and cannot be shared across frontend "
                "processes)"
            )
        # multi-frontend scales the frontend of a shared pool; without a
        # pool each frontend would run its own in-process model copy and
        # fragment adaptive batching N ways
        if self.frontend_workers >= 1 and self.parallel_workers < 1:
            raise ValueError(
                f"frontend_workers={self.frontend_workers} requires "
                "parallel_workers >= 1 (without a shared inference pool, "
                "each frontend process would load its own copy of every "
                "model)"
            )
        return self

    @model_validator(mode="after")
    def validate_worker_binary_needs_binary_tensor(self) -> Self:
        """
        Fail fast on ``rest_worker_binary`` without ``rest_binary_tensor``.

        Without the binary tensor extension enabled there are no binary
        frames to process in workers, so the flag would silently do
        nothing. Reject the misconfiguration instead of ignoring it.
        """
        if self.rest_worker_binary and not self.rest_binary_tensor:
            raise ValueError(
                "rest_worker_binary requires rest_binary_tensor to be enabled"
            )
        return self

    @model_validator(mode="after")
    def validate_fast_parse_needs_worker_json(self) -> Self:
        """
        Fail fast on ``rest_fast_parse`` misconfiguration.

        The flag requires ``rest_worker_json`` (raw bytes only reach a
        parse site on the worker JSON path) and the compiled native
        parser. A deployment that enables the flag without either is
        silently not getting what it asked for — reject it at startup
        instead, the same as every other flag-precondition check.
        """
        if self.rest_fast_parse and not self.rest_worker_json:
            raise ValueError("rest_fast_parse requires rest_worker_json to be enabled")
        if self.rest_fast_parse:
            from .codecs.fastspan import _load

            if _load() is None:
                raise ValueError(
                    "rest_fast_parse is enabled but the native parser "
                    "(mlserver/codecs/fastspan/libfastspan.so) is not "
                    "available in this installation. Build it (make "
                    "fastspan, or the image-build compile step) or "
                    "disable the flag."
                )
        return self

    root_path: str = ""
    """Set the ASGI root_path for applications submounted below a given URL path."""

    grpc_port: int = 8081
    """Port where to listen for gRPC connections."""

    grpc_max_message_length: int | None = None
    """Maximum length (i.e. size) of gRPC payloads."""

    grpc_raw_input_buffers: bool = False
    """Preserve raw FP32 buffers for unary gRPC and NumPy-compatible runtimes.

    Enable only for runtimes whose input codecs accept NumPy-backed data.
    Streaming and unsupported input representations retain normal conversion.
    """

    # CORS settings
    cors_settings: CORSSettings | None = None

    # Metrics settings
    metrics_endpoint: str | None = "/metrics"
    """
    Endpoint used to expose Prometheus metrics. Alternatively, can be set to
    `None` to disable it.
    """

    metrics_port: int = 8082
    """
    Port used to expose metrics endpoint.
    """

    metrics_rest_server_prefix: str = "rest_server"
    """
    Metrics rest server string prefix to be exported.
    """

    metrics_dir: str = DEFAULT_METRICS_DIR
    """
    Directory used to share metrics across parallel workers.
    Equivalent to the `PROMETHEUS_MULTIPROC_DIR` env var in
    `prometheus-client`.
    Note that this won't be used if the `parallel_workers` flag is disabled.
    By default, the `.metrics` folder of the current working directory will be
    used.
    """

    # Logging settings
    log_level: str = "INFO"
    """
    Application log level.  Accepts any Python logging level name:
    ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``.
    When ``debug`` is True this is overridden to ``DEBUG``.

    If a ``logging_settings`` file/dict is also provided, it takes final
    precedence and may override both ``log_level`` and ``debug``.
    """

    _VALID_LOG_LEVELS: ClassVar[frozenset[str]] = frozenset(
        {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    )

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        normalized = v.strip().upper()
        if normalized not in cls._VALID_LOG_LEVELS:
            warnings.warn(
                f"Unrecognised log_level {v!r}; defaulting to 'INFO'",
                UserWarning,
                stacklevel=2,
            )
            return "INFO"
        return normalized

    access_log: bool = True
    """
    Enable access logging for REST and gRPC endpoints.
    Independent of ``debug``. When enabled, logs each request except successful
    health-check GETs (/v2/health/live, /v2/health/ready, and
    /v2/models/\\*/ready), which are filtered unless ``debug`` is also True.
    Failed health-check responses are always logged.
    """

    use_structured_logging: bool = False
    """Use JSON-formatted structured logging instead of default format."""
    logging_settings: str | dict | None = None
    """Path to logging config file or dictionary configuration."""

    # OpenTelemetry Tracing settings
    tracing_server: str | None = None
    """Server name used to export OpenTelemetry tracing to collector service."""

    # Custom server settings
    _custom_rest_server_settings: dict | None = None
    _custom_metrics_server_settings: dict | None = None
    _custom_grpc_server_settings: dict | None = None

    gzip_enabled: bool = True
    """Enable GZipMiddleware."""

    @model_validator(mode="after")
    def validate_no_wildcard_cors(self) -> Self:
        """
        Prevent wildcard CORS origins.

        The '*' origin lets browser scripts from any origin read permitted
        responses, which is inappropriate for a production-ready server.
        """
        if self.cors_settings is not None:
            if "*" in (self.cors_settings.allow_origins or []):
                raise ValueError(
                    "Wildcard CORS origins ['*'] not allowed. "
                    "Specify explicit allowed origins or disable CORS settings."
                )

        return self


class ModelParameters(BaseSettings):
    """
    Parameters that apply only to a particular instance of a model.
    This can include things like model weights, or arbitrary ``extra``
    parameters particular to the underlying inference runtime.
    The main difference with respect to ``ModelSettings`` is that parameters
    can change on each instance (e.g. each version) of the model.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE_SETTINGS,
        env_prefix=ENV_PREFIX_MODEL_SETTINGS,
        extra="allow",
    )

    uri: str | None = None
    """
    URI where the model artifacts can be found.
    This path must be either absolute or relative to where MLServer is running.
    """

    version: str | None = None
    """Version of the model."""

    @field_validator("version", mode="before")
    @classmethod
    def _coerce_empty_version(cls, v: str | None) -> str | None:
        if v == "":
            return None
        return v

    environment_path: str | None = None
    """Path to a directory that contains the python environment to be used
    to load this model."""

    environment_tarball: str | None = None
    """Path to the environment tarball which should be used to load this
    model."""

    inference_pool_gid: str | None = None
    """Inference pool group id for this model.

    Models that share a group id (and environment) are served by the
    same isolated pool of inference workers; ``None`` uses the default
    shared pool. See the parallel inference guide for pool routing and
    isolation semantics.
    """

    autogenerate_inference_pool_gid: bool = False
    """Give this model a freshly generated group id, so it gets its own
    isolated inference worker pool instead of sharing one."""

    format: str | None = None
    """Format of the model (only available on certain runtimes)."""

    content_type: str | None = None
    """Default content type to use for requests and responses."""

    extra: dict | None = {}
    """Arbitrary settings, dependent on the inference runtime
    implementation."""

    @model_validator(mode="after")
    def set_inference_pool_gid(self) -> Self:
        if self.autogenerate_inference_pool_gid and self.inference_pool_gid is None:
            self.inference_pool_gid = str(uuid.uuid4())
        return self

    @model_validator(mode="after")
    def validate_no_custom_environments_in_production_mode(self) -> Self:
        """
        Prevent use of custom environments in PRODUCTION mode:
        - environment_tarball: Prevents unsafe tarball extraction
        - environment_path: Prevents sys.path injection attacks

        In PRODUCTION mode (when trusted runtimes allowlist exists), all dependencies
        must be pre-installed in the container image.
        """
        allowed = _load_image_baked_allowed_model_implementations(
            _get_trusted_runtimes_artifact_path()
        )

        # Only enforce in PRODUCTION mode (when allowlist file exists)
        if allowed is not None:
            if self.environment_tarball is not None:
                raise ValueError(
                    "environment_tarball is not allowed in PRODUCTION mode. "
                    "All dependencies must be pre-installed in the container image. "
                    "Remove the trusted runtimes allowlist file to use custom envs."
                )
            if self.environment_path is not None:
                raise ValueError(
                    "environment_path is not allowed in PRODUCTION mode. "
                    "All dependencies must be pre-installed in the container image. "
                    "Remove the trusted runtimes allowlist file to use custom envs."
                )

        return self


class ModelSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE_SETTINGS,
        env_prefix=ENV_PREFIX_MODEL_SETTINGS,
        # > For compatibility with pydantic 1.x BaseSettings you
        # > should use extra=ignore: [1]
        #
        # [1] https://docs.pydantic.dev/2.7/concepts/pydantic_settings/#dotenv-env-support  # noqa: E501
        extra="ignore",
    )

    # Source points to the file where model settings were loaded from
    _source: str | None = None

    def __init__(self, *args, **kwargs):
        # Ensure we still support inline init, e.g.
        # `ModelSettings(implementation=SumModel)`.
        implementation = kwargs.get("implementation", None)
        if inspect.isclass(implementation):
            kwargs["implementation"] = _get_import_path(implementation)

        super().__init__(*args, **kwargs)

    @classmethod
    def parse_file(cls, path: str) -> Self:  # type: ignore
        path = os.path.abspath(path)
        with open(path, "r") as f:
            obj = json.load(f)
            if isinstance(obj, dict):
                obj["_source"] = path

        try:
            return cls.model_validate(obj)
        except ValidationError as exc:
            # Repository settings may omit the name and derive it from the
            # containing directory. Retry only for that file-backed case;
            # environment-only settings must still provide a name.
            if isinstance(obj, dict) and _is_missing_or_empty_field_error(exc, "name"):
                model_directory = os.path.dirname(path)
                obj["name"] = os.path.basename(model_directory)
                return cls.model_validate(obj)
            raise

    @classmethod
    def model_validate(cls, obj: Any) -> Self:  # type: ignore
        source = None
        if isinstance(obj, dict):
            obj = obj.copy()
            source = obj.pop("_source", None)
        model_settings = super().model_validate(obj)
        if source:
            model_settings._source = source

        return model_settings

    @model_validator(mode="after")
    def validate_trusted_runtime(self) -> Self:
        # Step 1 (early validation): reject untrusted runtime import paths
        # while parsing settings so repository discovery can skip bad model
        # entries without taking down server startup.
        self.implementation_ = canonicalize_runtime_import_path(self.implementation_)
        _assert_trusted_runtime_import_path(self.implementation_)
        return self

    # Custom model class implementation
    #
    # NOTE: The `implementation_` attr will only point to the string import.
    #
    # The actual import will occur within the `implementation` property - think
    # of this as a lazy import.
    #
    # You should always use `model_settings.implementation` and treat
    # `implementation_` as a private attr.

    @property
    def implementation(self) -> type["MLModel"]:
        # Step 2 (defense in depth): validate again at access time in case
        # implementation_ was mutated programmatically after model validation.
        implementation = self.implementation_
        if not isinstance(implementation, str):
            raise ValueError("Model implementation has an invalid import path.")
        implementation = canonicalize_runtime_import_path(implementation)
        _assert_trusted_runtime_import_path(implementation)
        self.implementation_ = implementation

        # Check if we're in development mode (no allowlist file)
        allowed = _load_image_baked_allowed_model_implementations(
            _get_trusted_runtimes_artifact_path()
        )

        # In development mode, support dynamic loading from model folder
        if allowed is None and self._source:
            # Get a nice path to the model's (disk) location
            model_folder = os.path.dirname(self._source)

            # Temporarily inject the model's module into the Python system path
            logger.debug(
                "Development mode: attempting dynamic load of %s from %s",
                implementation,
                model_folder,
            )
            with _extra_sys_path(model_folder):
                runtime = _reload_module(implementation, model_folder)
                if runtime is not None:
                    # The folder-local path already resolved the
                    # runtime inside its rollback block: use that
                    # object directly (one lookup per load — a second
                    # lookup could observe a different module state).
                    return runtime
                return import_string(implementation)  # type: ignore

        # Production mode or no source file: use standard import path only
        return import_string(implementation)  # type: ignore

    @implementation.setter
    def implementation(self, value: type["MLModel"]):
        import_path = _get_import_path(value)
        import_path = canonicalize_runtime_import_path(import_path)
        _assert_trusted_runtime_import_path(import_path)
        self.implementation_ = import_path

    implementation_: str = Field(
        validation_alias=AliasChoices(
            "implementation", "MLSERVER_MODEL_IMPLEMENTATION"
        ),
        serialization_alias="implementation",
    )

    @property
    def version(self) -> str | None:
        params = self.parameters
        if params is not None:
            return params.version
        return None

    name: str
    """Name of the model."""

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Model name must not be blank or whitespace-only")
        return value

    # Model metadata
    platform: str = ""
    """Framework used to train and serialise the model (e.g. sklearn)."""

    versions: list[str] = []
    """Versions of dependencies used to train the model (e.g.
    sklearn/0.20.1)."""

    inputs: list[MetadataTensor] = []
    """Metadata about the inputs accepted by the model."""

    outputs: list[MetadataTensor] = []
    """Metadata about the outputs returned by the model."""

    # Parallel settings
    parallel_workers: int | None = Field(
        None,
        deprecated=True,
        description=(
            "Setting a worker count per model is deprecated. You can still set this "
            "field to 0 or less to opt this model out of parallel inference and run "
            "it in the main server process. Positive values and omission use the "
            "server-level `parallel_workers` setting. The opt-out is rejected when "
            "`frontend_workers` is at least one: frontend processes dispatch every "
            "request through the shared inference pool."
        ),
    )

    # Adaptive Batching settings (disabled by default)
    max_batch_size: int = 0
    """When adaptive batching is enabled, maximum number of requests to group
    together in a single batch."""

    max_batch_time: float = 0.0
    """When adaptive batching is enabled, maximum amount of time (in seconds)
    to wait for enough requests to build a full batch."""

    """*Python path* to the inference runtime to use to serve this model (e.g.
    ``mlserver_sklearn.SKLearnModel``)."""

    # Model parameters are meant to be set directly by the MLServer runtime.
    # However, it's also possible to override them manually.
    parameters: ModelParameters | None = None
    """Extra parameters for each instance of this model."""
