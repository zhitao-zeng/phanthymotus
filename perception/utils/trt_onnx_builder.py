"""
utils/trt_onnx_builder.py — Isolated TensorRT ONNX→engine builder for Jetson.

Designed to run in a dedicated subprocess (``python3 -m utils.trt_onnx_builder``)
so 100% of TensorRT's ONNX parser, tactic timing, and builder host/device memory
is returned to the OS immediately upon exit before inference sessions load.

Key safety guarantees:
- Bounded workspace memory pool (default 384 MiB, fallback/floor 96 MiB
  matching the verified TensorRT 10.4.0 build contract for 461c-lighter) and
  builder optimization level 1 with FP16 enabled, TF32 explicitly cleared, and
  explicit FP32 I/O.
- Deterministic policy digest covering (onnx_sha256, trt_version, fp16, tf32,
  opt_level, workspace_mb, fp32_policy_version) so policy changes never
  silently reuse an incompatible cached engine.
- Native FP16 policy (`461c-fp16-native-v1`, 0 per-layer FP32 overrides) by
  default matching `jp6_build.py` / `TRT_INVESTIGATION.md`, while preserving
  opt-in legacy `e864-fp32-v1` surgical FP32 precision constraints.
- Strict dtype guard: NEVER overrides precision or output type on non-floating
  (INT32/INT64/BOOL) tensors.
- Atomic writes (tmp -> fsync -> os.replace) for both engine and .meta.json,
  with .meta.json written last as the cache commit marker.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MIN_WORKSPACE_MB = 96
DEFAULT_WORKSPACE_MB = 384
FALLBACK_WORKSPACE_MB = 96
DEFAULT_OPT_LEVEL = 1
DEFAULT_TF32 = False
LEGACY_FP32_POLICY_VERSION = "e864-fp32-v1"
FP32_POLICY_VERSION = "461c-fp16-native-v1"
ALLOWED_FP32_POLICIES = frozenset((FP32_POLICY_VERSION, LEGACY_FP32_POLICY_VERSION))

# Subgraph name fragments identified by FP16 activation-range audit on dual-branch
# OV-DEIM-M + YOLOE26s (e864): decoder RMSNorm Pow hits 1.62e6 (>65504 FP16 max),
# decoder inverse-sigmoid Div hits 1.3e4, decoder self-attn MatMul hits 1.17e4,
# and vote/enc_score_head perform sensitive score normalization/fusion.
FP32_SENSITIVE_NAME_FRAGMENTS = (
    "/decoder/decoder/",
    "/vote/",
    "/enc_score_head/",
)

_UNARY_FP32_OP_NAMES = ("SQRT", "RECIP", "EXP", "LOG")
_ELEMENTWISE_FP32_OP_NAMES = ("DIV", "POW")
_ELEMENTWISE_SCOPED_FP32_OP_NAMES = ("SUM", "SUB", "PROD", "DIV", "POW", "MAX", "MIN")

# Fallback name tokens if a TRT binding cannot expose layer.op directly.
_UNARY_NAME_TOKENS = ("/Sqrt", "/Recip", "/Exp", "/Log")
_ELEMENTWISE_NAME_TOKENS = ("/Div", "/Pow")


def sha256_file(path: str | Path) -> tuple[int, str]:
    """Return (byte_size, hex_sha256) by streaming a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    total = 0
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            total += len(chunk)
    return total, digest.hexdigest()


def meta_path_for(engine_path: str | Path) -> str:
    return f"{engine_path}.meta.json"


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def resolve_build_policy(
    *,
    fp16: bool = True,
    tf32: bool | None = None,
    workspace_mb: int | None = None,
    opt_level: int | None = None,
    fp32_policy_version: str | None = None,
) -> dict[str, Any]:
    """Resolve effective TRT build settings from explicit overrides or env vars."""
    use_tf32 = (
        bool(tf32)
        if tf32 is not None
        else _parse_bool_env("VOP_TRT_TF32", DEFAULT_TF32)
    )
    ws_mb = (
        int(workspace_mb)
        if workspace_mb is not None
        else int(os.environ.get("VOP_TRT_WORKSPACE_MB", str(DEFAULT_WORKSPACE_MB)))
    )
    opt_lvl = (
        int(opt_level)
        if opt_level is not None
        else int(os.environ.get("VOP_TRT_OPT_LEVEL", str(DEFAULT_OPT_LEVEL)))
    )
    policy_ver = (
        str(fp32_policy_version).strip()
        if fp32_policy_version is not None
        else (os.environ.get("VOP_TRT_FP32_POLICY", "").strip() or FP32_POLICY_VERSION)
    )
    if ws_mb < MIN_WORKSPACE_MB:
        raise ValueError(
            f"workspace_mb must be >= {MIN_WORKSPACE_MB} MiB (got {ws_mb}); "
            "smaller workspaces fail TensorRT 10.4 tactic selection"
        )
    if policy_ver not in ALLOWED_FP32_POLICIES:
        raise ValueError(
            f"Unknown fp32_policy_version {policy_ver!r}; "
            f"expected one of {sorted(ALLOWED_FP32_POLICIES)}"
        )
    return {
        "fp16": bool(fp16),
        "tf32": use_tf32,
        "workspace_mb": ws_mb,
        "opt_level": opt_lvl,
        "fp32_policy_version": policy_ver,
    }


def compute_build_policy_digest(
    onnx_sha256: str,
    trt_version: str,
    *,
    fp16: bool = True,
    tf32: bool | None = None,
    opt_level: int | None = None,
    workspace_mb: int | None = None,
    fp32_policy_version: str | None = None,
) -> str:
    """Return a short deterministic digest covering all cache-affecting build knobs."""
    policy = resolve_build_policy(
        fp16=fp16,
        tf32=tf32,
        workspace_mb=workspace_mb,
        opt_level=opt_level,
        fp32_policy_version=fp32_policy_version,
    )
    canonical = json.dumps(
        {
            "onnx_sha256": str(onnx_sha256),
            "trt_version": str(trt_version),
            "fp16": policy["fp16"],
            "tf32": policy["tf32"],
            "opt_level": policy["opt_level"],
            "workspace_mb": policy["workspace_mb"],
            "fp32_policy_version": policy["fp32_policy_version"],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def validate_engine_cache(
    engine_path: str | Path,
    expected_onnx_sha256: str,
    expected_trt_version: str,
    *,
    expected_policy_digest: str | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any] | None:
    """Return validated metadata dict if engine + .meta.json match, else None."""
    engine_file = Path(engine_path)
    meta_file = Path(meta_path_for(engine_file))
    if not engine_file.is_file() or not meta_file.is_file():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("onnx_sha256") != expected_onnx_sha256:
        return None
    if meta.get("trt_version") != expected_trt_version:
        return None
    if expected_policy_digest is not None:
        if meta.get("policy_digest") != expected_policy_digest:
            return None
    expected_bytes = meta.get("engine_bytes")
    expected_sha = meta.get("engine_sha256")
    if not isinstance(expected_bytes, int) or expected_bytes <= 0 or not expected_sha:
        return None
    try:
        actual_bytes = engine_file.stat().st_size
    except OSError:
        return None
    if actual_bytes != expected_bytes:
        return None
    if verify_sha256:
        _, actual_sha = sha256_file(engine_file)
        if actual_sha != expected_sha:
            return None
    return meta


def _float_dtypes(trt) -> set:
    dtypes = set()
    for name in ("FLOAT", "HALF", "BF16"):
        member = getattr(trt.DataType, name, None)
        if member is not None:
            dtypes.add(member)
    return dtypes


def _layer_op(trt, layer, subclass_name: str):
    """Read layer.op safely, downcasting pybind11 ILayer if needed."""
    if hasattr(layer, "op"):
        return layer.op
    cls = getattr(trt, subclass_name, None)
    if cls is not None:
        try:
            layer.__class__ = cls
            if hasattr(layer, "op"):
                return layer.op
        except (TypeError, AttributeError):
            return None
    return None


def _all_io_floating(layer, float_types: set) -> bool:
    """Return True only if every non-null input and output tensor is floating-point."""
    num_in = int(getattr(layer, "num_inputs", 0))
    num_out = int(getattr(layer, "num_outputs", 0))
    if num_in <= 0 or num_out <= 0:
        return False
    saw_float_out = False
    for idx in range(num_in):
        tensor = layer.get_input(idx)
        if tensor is not None and tensor.dtype not in float_types:
            return False
    for idx in range(num_out):
        tensor = layer.get_output(idx)
        if tensor is not None:
            if tensor.dtype not in float_types:
                return False
            saw_float_out = True
    return saw_float_out


def should_pin_layer_fp32(trt, layer) -> tuple[bool, str]:
    """Decide whether a TRT layer should be constrained to FP32.

    Returns (pin, reason). Structural/non-compute layers and any layer touching
    non-floating tensors are NEVER pinned.
    """
    float_types = _float_dtypes(trt)
    if not _all_io_floating(layer, float_types):
        return False, ""

    lt = layer.type
    layer_name = str(getattr(layer, "name", "") or "")
    lt_enum = trt.LayerType

    always_types = {
        getattr(lt_enum, name, None): name.lower()
        for name in ("NORMALIZATION", "SOFTMAX", "REDUCE", "GRID_SAMPLE")
    }
    always_types.pop(None, None)
    if lt in always_types:
        return True, always_types[lt]

    unary_type = getattr(lt_enum, "UNARY", None)
    if unary_type is not None and lt == unary_type:
        op = _layer_op(trt, layer, "IUnaryLayer")
        unary_ops = {
            getattr(trt.UnaryOperation, name, None)
            for name in _UNARY_FP32_OP_NAMES
        } - {None}
        if op is not None:
            if op in unary_ops:
                return True, "unary"
        elif any(tok in layer_name for tok in _UNARY_NAME_TOKENS):
            return True, "unary_name"

    elem_type = getattr(lt_enum, "ELEMENTWISE", None)
    if elem_type is not None and lt == elem_type:
        op = _layer_op(trt, layer, "IElementWiseLayer")
        elem_ops = {
            getattr(trt.ElementWiseOperation, name, None)
            for name in _ELEMENTWISE_FP32_OP_NAMES
        } - {None}
        if op is not None:
            if op in elem_ops:
                return True, "elementwise"
        elif any(tok in layer_name for tok in _ELEMENTWISE_NAME_TOKENS):
            return True, "elementwise_name"

    # Name-scoped FP32 protection for high-dynamic-range decoder / score-fusion subgraphs.
    if any(fragment in layer_name for fragment in FP32_SENSITIVE_NAME_FRAGMENTS):
        scoped_direct = {
            getattr(lt_enum, name, None): f"scoped_{name.lower()}"
            for name in ("MATRIX_MULTIPLY", "ACTIVATION", "SCALE")
        }
        scoped_direct.pop(None, None)
        if lt in scoped_direct:
            return True, scoped_direct[lt]
        if elem_type is not None and lt == elem_type:
            op = _layer_op(trt, layer, "IElementWiseLayer")
            scoped_elem_ops = {
                getattr(trt.ElementWiseOperation, name, None)
                for name in _ELEMENTWISE_SCOPED_FP32_OP_NAMES
            } - {None}
            if op is None or op in scoped_elem_ops:
                return True, "scoped_elementwise"

    return False, ""


def apply_fp32_precision_constraints(trt, network) -> dict[str, Any]:
    """Pin sensitive floating-point layers to FP32 while preserving integer/bool I/O."""
    float_types = _float_dtypes(trt)
    total = int(network.num_layers)
    pinned = 0
    by_reason: dict[str, int] = {}

    for idx in range(total):
        layer = network.get_layer(idx)
        pin, reason = should_pin_layer_fp32(trt, layer)
        if not pin:
            continue
        layer.precision = trt.DataType.FLOAT
        for out_idx in range(int(layer.num_outputs)):
            tensor = layer.get_output(out_idx)
            if tensor is not None and tensor.dtype in float_types:
                layer.set_output_type(out_idx, trt.DataType.FLOAT)
        pinned += 1
        by_reason[reason] = by_reason.get(reason, 0) + 1

    return {
        "total_layers": total,
        "fp32_protected_layers": pinned,
        "by_reason": by_reason,
    }


def _atomic_write_bytes_and_sha256(path: str | Path, buffer_obj) -> tuple[int, str]:
    """Stream-write a buffer/memoryview atomically via tmp + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}"
    view = memoryview(buffer_obj).cast("B")
    digest = hashlib.sha256()
    chunk_size = 4 * 1024 * 1024
    total = len(view)
    try:
        with open(tmp_path, "wb") as stream:
            for offset in range(0, total, chunk_size):
                chunk = view[offset : offset + chunk_size]
                stream.write(chunk)
                digest.update(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return total, digest.hexdigest()


def _atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}"
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with open(tmp_path, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _configure_dynamic_profiles_if_needed(builder, network, config) -> int:
    """Add a fallback (1, 3, 768, 768) profile only if any network input is dynamic."""
    dynamic_inputs = []
    for idx in range(int(network.num_inputs)):
        tensor = network.get_input(idx)
        shape = tuple(int(d) for d in tensor.shape)
        if any(d < 0 for d in shape):
            dynamic_inputs.append((tensor.name, shape))
    if not dynamic_inputs:
        return 0
    profile = builder.create_optimization_profile()
    defaults = (1, 3, 768, 768)
    for name, shape in dynamic_inputs:
        fixed = tuple(
            dim if dim > 0 else (defaults[i] if i < len(defaults) else 1)
            for i, dim in enumerate(shape)
        )
        profile.set_shape(name, fixed, fixed, fixed)
        log.info("[trt_onnx_builder] added explicit profile %s: %s", name, fixed)
    config.add_optimization_profile(profile)
    return len(dynamic_inputs)


def build_engine_from_onnx(
    onnx_path: str | Path,
    engine_path: str | Path,
    *,
    onnx_sha256: str | None = None,
    fp16: bool = True,
    tf32: bool | None = None,
    workspace_mb: int | None = None,
    opt_level: int | None = None,
    fp32_policy_version: str | None = None,
) -> dict[str, Any]:
    """Parse ONNX and build a serialized TensorRT engine with atomic write + metadata."""
    import tensorrt as trt

    onnx_file = Path(onnx_path)
    engine_file = Path(engine_path)
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_file}")

    actual_onnx_bytes, actual_onnx_sha = sha256_file(onnx_file)
    if onnx_sha256 and actual_onnx_sha != onnx_sha256:
        raise ValueError(
            f"ONNX SHA256 mismatch for {onnx_file}: "
            f"expected {onnx_sha256}, got {actual_onnx_sha}"
        )

    trt_version = str(getattr(trt, "__version__", "unknown"))
    policy = resolve_build_policy(
        fp16=fp16,
        tf32=tf32,
        workspace_mb=workspace_mb,
        opt_level=opt_level,
        fp32_policy_version=fp32_policy_version,
    )
    use_tf32 = policy["tf32"]
    ws_mb = policy["workspace_mb"]
    opt_lvl = policy["opt_level"]
    policy_ver = policy["fp32_policy_version"]
    policy_digest = compute_build_policy_digest(
        actual_onnx_sha,
        trt_version,
        fp16=fp16,
        tf32=use_tf32,
        opt_level=opt_lvl,
        workspace_mb=ws_mb,
        fp32_policy_version=policy_ver,
    )

    verbose = os.environ.get("VOP_TRT_VERBOSE", "").strip().lower() in ("1", "true", "yes")
    logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
    init_plugins = getattr(trt, "init_libnvinfer_plugins", None)
    if callable(init_plugins):
        init_plugins(logger, "")
    builder = trt.Builder(logger)

    flags = 0
    explicit_batch = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    if explicit_batch is not None:
        flags = 1 << int(explicit_batch)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    t0 = time.monotonic()
    log.info(
        "[trt_onnx_builder] parsing %s (%d B, sha256=%s) with TensorRT %s",
        onnx_file, actual_onnx_bytes, actual_onnx_sha[:12], trt_version,
    )
    if not parser.parse_from_file(str(onnx_file)):
        errors = [str(parser.get_error(i)) for i in range(int(parser.num_errors))]
        raise RuntimeError(
            f"TensorRT OnnxParser failed on {onnx_file} ({len(errors)} errors): "
            + "; ".join(errors[:5])
        )

    inputs_summary = [
        (
            network.get_input(i).name,
            tuple(int(d) for d in network.get_input(i).shape),
            str(getattr(network.get_input(i), "dtype", "")),
        )
        for i in range(int(network.num_inputs))
    ]
    outputs_summary = [
        (
            network.get_output(i).name,
            tuple(int(d) for d in network.get_output(i).shape),
            str(getattr(network.get_output(i), "dtype", "")),
        )
        for i in range(int(network.num_outputs))
    ]
    log.info(
        "[trt_onnx_builder] parsed %d layers, inputs=%s, outputs=%s",
        int(network.num_layers), inputs_summary, outputs_summary,
    )

    precision_stats: dict[str, Any] = {
        "total_layers": int(network.num_layers),
        "fp32_protected_layers": 0,
        "by_reason": {},
    }
    apply_legacy_fp32_pins = bool(fp16) and policy_ver == LEGACY_FP32_POLICY_VERSION
    if apply_legacy_fp32_pins:
        precision_stats = apply_fp32_precision_constraints(trt, network)
        log.info(
            "[trt_onnx_builder] FP16 enabled with %d/%d legacy FP32-protected layers (%s): %s",
            precision_stats["fp32_protected_layers"],
            precision_stats["total_layers"],
            policy_ver,
            precision_stats["by_reason"],
        )
    elif fp16:
        log.info(
            "[trt_onnx_builder] FP16 enabled with native graph precision "
            "(policy=%s, tf32=%s, 0 per-layer FP32 overrides; explicit FP32 I/O preserved)",
            policy_ver,
            use_tf32,
        )

    def _run_build(try_ws_mb: int):
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(try_ws_mb) << 20)
        if hasattr(config, "builder_optimization_level"):
            config.builder_optimization_level = opt_lvl
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            if apply_legacy_fp32_pins:
                prefer_flag = getattr(trt.BuilderFlag, "PREFER_PRECISION_CONSTRAINTS", None)
                if prefer_flag is not None:
                    config.set_flag(prefer_flag)
        tf32_flag = getattr(trt.BuilderFlag, "TF32", None)
        if tf32_flag is not None:
            if use_tf32:
                config.set_flag(tf32_flag)
            elif hasattr(config, "clear_flag"):
                config.clear_flag(tf32_flag)
        _configure_dynamic_profiles_if_needed(builder, network, config)
        log.info(
            "[trt_onnx_builder] building serialized network "
            "(fp16=%s, tf32=%s, workspace=%d MiB, opt_level=%d, policy=%s)...",
            fp16, use_tf32, try_ws_mb, opt_lvl, policy_ver,
        )
        return builder.build_serialized_network(network, config)

    used_ws_mb = ws_mb
    serialized = _run_build(ws_mb)
    if serialized is None and ws_mb > FALLBACK_WORKSPACE_MB:
        log.warning(
            "[trt_onnx_builder] build returned None at workspace=%d MiB; retrying at %d MiB",
            ws_mb, FALLBACK_WORKSPACE_MB,
        )
        used_ws_mb = FALLBACK_WORKSPACE_MB
        serialized = _run_build(FALLBACK_WORKSPACE_MB)

    if serialized is None:
        raise RuntimeError(
            f"TensorRT build_serialized_network returned None for {onnx_file} "
            f"(trt={trt_version}, fp16={fp16}, tf32={use_tf32}, workspace_mb={used_ws_mb})"
        )

    engine_bytes, engine_sha = _atomic_write_bytes_and_sha256(engine_file, serialized)
    del serialized
    build_seconds = round(time.monotonic() - t0, 2)

    metadata = {
        "onnx_sha256": actual_onnx_sha,
        "onnx_bytes": actual_onnx_bytes,
        "trt_version": trt_version,
        "engine_sha256": engine_sha,
        "engine_bytes": engine_bytes,
        "fp16": bool(fp16),
        "tf32": bool(use_tf32),
        "workspace_mb": used_ws_mb,
        "requested_workspace_mb": ws_mb,
        "opt_level": opt_lvl,
        "fp32_policy_version": policy_ver,
        "policy_digest": policy_digest,
        "total_layers": precision_stats["total_layers"],
        "fp32_protected_layers": precision_stats["fp32_protected_layers"],
        "fp32_protected_by_reason": precision_stats["by_reason"],
        "build_seconds": build_seconds,
    }
    _atomic_write_json(meta_path_for(engine_file), metadata)
    log.info(
        "[trt_onnx_builder] built %s (engine_bytes=%d, sha256=%s, opt_level=%d, workspace_mb=%d) in %.2fs",
        engine_file, engine_bytes, engine_sha[:12], opt_lvl, used_ws_mb, build_seconds,
    )
    return metadata


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a serialized TensorRT engine from ONNX with explicit precision policy."
    )
    parser.add_argument("--onnx", required=True, help="Path to input ONNX file")
    parser.add_argument("--engine", required=True, help="Path to output TensorRT engine file")
    parser.add_argument("--onnx-sha256", default=None, help="Expected input ONNX SHA-256")
    parser.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.add_argument("--tf32", dest="tf32", action="store_true", default=None)
    parser.add_argument("--no-tf32", dest="tf32", action="store_false")
    parser.add_argument("--workspace-mb", type=int, default=None)
    parser.add_argument("--opt-level", type=int, default=None)
    parser.add_argument(
        "--fp32-policy",
        default=None,
        choices=sorted(ALLOWED_FP32_POLICIES),
    )
    args = parser.parse_args(argv)
    if args.workspace_mb is not None and args.workspace_mb < MIN_WORKSPACE_MB:
        parser.error(
            f"--workspace-mb must be >= {MIN_WORKSPACE_MB} (got {args.workspace_mb})"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    args = _parse_args(argv)
    try:
        meta = build_engine_from_onnx(
            args.onnx,
            args.engine,
            onnx_sha256=args.onnx_sha256,
            fp16=args.fp16,
            tf32=args.tf32,
            workspace_mb=args.workspace_mb,
            opt_level=args.opt_level,
            fp32_policy_version=args.fp32_policy,
        )
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            log.error("[trt_onnx_builder] ENOSPC while writing %s: %s", args.engine, exc)
            return errno.ENOSPC
        raise
    print(json.dumps(meta, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
