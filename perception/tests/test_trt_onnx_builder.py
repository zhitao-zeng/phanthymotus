"""
tests/test_trt_onnx_builder.py — Unit tests for utils/trt_onnx_builder.py and
461c JP6.1 VOP bundle registration (host-side, no GPU / TensorRT required).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import model_downloader as md  # noqa: E402
from utils import trt_onnx_builder as tb  # noqa: E402


# ── fake TensorRT stubs ──────────────────────────────────────────────────────

class _FakeDataType:
    FLOAT = "FLOAT"
    HALF = "HALF"
    INT32 = "INT32"
    INT64 = "INT64"
    BOOL = "BOOL"


class _FakeLayerType:
    CONVOLUTION = "CONVOLUTION"
    MATRIX_MULTIPLY = "MATRIX_MULTIPLY"
    NORMALIZATION = "NORMALIZATION"
    SOFTMAX = "SOFTMAX"
    REDUCE = "REDUCE"
    GRID_SAMPLE = "GRID_SAMPLE"
    UNARY = "UNARY"
    ELEMENTWISE = "ELEMENTWISE"
    ACTIVATION = "ACTIVATION"
    SCALE = "SCALE"
    CONSTANT = "CONSTANT"
    CAST = "CAST"
    TOPK = "TOPK"
    GATHER = "GATHER"
    SHUFFLE = "SHUFFLE"


class _FakeUnaryOp:
    SQRT = "SQRT"
    RECIP = "RECIP"
    EXP = "EXP"
    LOG = "LOG"
    ABS = "ABS"
    NEG = "NEG"


class _FakeElemOp:
    SUM = "SUM"
    SUB = "SUB"
    PROD = "PROD"
    DIV = "DIV"
    POW = "POW"
    MAX = "MAX"
    MIN = "MIN"
    EQUAL = "EQUAL"
    GREATER = "GREATER"


class _FakeTensor:
    def __init__(self, name: str, dtype, shape=(1, 3, 768, 768)):
        self.name = name
        self.dtype = dtype
        self.shape = shape


class _FakeLayer:
    def __init__(self, name: str, ltype, inputs, outputs, op=None):
        self.name = name
        self.type = ltype
        self._inputs = list(inputs)
        self._outputs = list(outputs)
        if op is not None:
            self.op = op
        self.precision = None
        self.output_types: dict[int, object] = {}

    @property
    def num_inputs(self):
        return len(self._inputs)

    @property
    def num_outputs(self):
        return len(self._outputs)

    def get_input(self, idx):
        return self._inputs[idx]

    def get_output(self, idx):
        return self._outputs[idx]

    def set_output_type(self, idx, dtype):
        self.output_types[idx] = dtype


class _FakeNetwork:
    def __init__(self, layers, inputs=None, outputs=None):
        self._layers = list(layers)
        self._inputs = list(inputs or [_FakeTensor("images", _FakeDataType.FLOAT, (1, 3, 768, 768))])
        self._outputs = list(outputs or [_FakeTensor("output0", _FakeDataType.FLOAT, (1, 150, 6))])

    @property
    def num_layers(self):
        return len(self._layers)

    def get_layer(self, idx):
        return self._layers[idx]

    @property
    def num_inputs(self):
        return len(self._inputs)

    def get_input(self, idx):
        return self._inputs[idx]

    @property
    def num_outputs(self):
        return len(self._outputs)

    def get_output(self, idx):
        return self._outputs[idx]


def _fake_trt_module():
    mod = types.SimpleNamespace(
        __version__="10.4.0.26",
        DataType=_FakeDataType,
        LayerType=_FakeLayerType,
        UnaryOperation=_FakeUnaryOp,
        ElementWiseOperation=_FakeElemOp,
        BuilderFlag=types.SimpleNamespace(
            FP16="FP16",
            TF32="TF32",
            PREFER_PRECISION_CONSTRAINTS="PREFER_PRECISION_CONSTRAINTS",
        ),
        MemoryPoolType=types.SimpleNamespace(WORKSPACE="WORKSPACE"),
        NetworkDefinitionCreationFlag=types.SimpleNamespace(EXPLICIT_BATCH=0),
        Logger=types.SimpleNamespace(WARNING=1, INFO=2),
    )
    return mod


# ── precision constraint tests ───────────────────────────────────────────────

def test_fp32_constraints_protect_sensitive_float_ops_and_never_touch_int_or_bool():
    trt = _fake_trt_module()
    f32 = lambda n: _FakeTensor(n, _FakeDataType.FLOAT)
    i32 = lambda n: _FakeTensor(n, _FakeDataType.INT32)
    i64 = lambda n: _FakeTensor(n, _FakeDataType.INT64)
    b0 = lambda n: _FakeTensor(n, _FakeDataType.BOOL)

    layers = [
        # Must be pinned (global sensitive float ops)
        _FakeLayer("/m/m1/model/backbone/dinov3/blocks.0/norm1/LayerNormalization",
                   _FakeLayerType.NORMALIZATION, [f32("x")], [f32("y")]),
        _FakeLayer("/m/m1/model/backbone/dinov3/blocks.0/attn/Softmax",
                   _FakeLayerType.SOFTMAX, [f32("x")], [f32("y")]),
        _FakeLayer("/m/m1/model/decoder/decoder/layers.0/norm1/ReduceMean",
                   _FakeLayerType.REDUCE, [f32("x")], [f32("y")]),
        _FakeLayer("/m/m1/model/decoder/decoder/layers.0/cross_attn/GridSample",
                   _FakeLayerType.GRID_SAMPLE, [f32("img"), f32("grid")], [f32("y")]),
        _FakeLayer("/m/m1/model/decoder/decoder/layers.0/norm1/Pow",
                   _FakeLayerType.ELEMENTWISE, [f32("x"), f32("two")], [f32("y")], op=_FakeElemOp.POW),
        _FakeLayer("/m/m1/model/decoder/decoder/Div",
                   _FakeLayerType.ELEMENTWISE, [f32("a"), f32("b")], [f32("y")], op=_FakeElemOp.DIV),
        _FakeLayer("/m/m1/model/decoder/decoder/Log",
                   _FakeLayerType.UNARY, [f32("x")], [f32("y")], op=_FakeUnaryOp.LOG),
        _FakeLayer("/m/m2/Sqrt",
                   _FakeLayerType.UNARY, [f32("x")], [f32("y")], op=_FakeUnaryOp.SQRT),
        # Must be pinned (name-scoped decoder/vote/enc_score_head float ops)
        _FakeLayer("/m/m1/model/decoder/decoder/layers.3/self_attn/MatMul_3",
                   _FakeLayerType.MATRIX_MULTIPLY, [f32("q"), f32("k")], [f32("y")]),
        _FakeLayer("/m/m1/model/decoder/decoder/layers.0/norm1/Add",
                   _FakeLayerType.ELEMENTWISE, [f32("a"), f32("eps")], [f32("y")], op=_FakeElemOp.SUM),
        _FakeLayer("/m/vote/Mul_20",
                   _FakeLayerType.ELEMENTWISE, [f32("a"), f32("b")], [f32("y")], op=_FakeElemOp.PROD),
        # Must stay FP16 (heavy backbone compute ops)
        _FakeLayer("/m/m1/model/backbone/convs.0/Conv",
                   _FakeLayerType.CONVOLUTION, [f32("x")], [f32("y")]),
        _FakeLayer("/m/m1/model/backbone/dinov3/blocks.0/mlp/MatMul",
                   _FakeLayerType.MATRIX_MULTIPLY, [f32("x"), f32("w")], [f32("y")]),
        _FakeLayer("/m/m2/model/model/model.2/Add",
                   _FakeLayerType.ELEMENTWISE, [f32("a"), f32("b")], [f32("y")], op=_FakeElemOp.SUM),
        # Must NEVER be touched (INT32 / INT64 / BOOL inputs or outputs!)
        _FakeLayer("/m/m1/shape/Div_int",
                   _FakeLayerType.ELEMENTWISE, [i64("a"), i64("b")], [i64("y")], op=_FakeElemOp.DIV),
        _FakeLayer("/m/m1/model/decoder/decoder/Greater_bool",
                   _FakeLayerType.ELEMENTWISE, [f32("a"), f32("b")], [b0("mask")], op=_FakeElemOp.GREATER),
        _FakeLayer("/m/m1/TopK",
                   _FakeLayerType.TOPK, [f32("scores")], [f32("vals"), i32("idx")]),
        _FakeLayer("/m/m1/Cast_to_int",
                   _FakeLayerType.CAST, [f32("x")], [i64("y")]),
        _FakeLayer("/m/vote/Gather_int",
                   _FakeLayerType.GATHER, [f32("data"), i32("idx")], [f32("y")]),
    ]

    net = _FakeNetwork(layers)
    stats = tb.apply_fp32_precision_constraints(trt, net)
    assert stats["total_layers"] == len(layers)
    assert stats["fp32_protected_layers"] == 11

    for layer in layers[:11]:
        assert layer.precision == _FakeDataType.FLOAT, f"expected FP32 on {layer.name}"
        assert layer.output_types == {0: _FakeDataType.FLOAT}, f"expected FP32 output on {layer.name}"

    for layer in layers[11:]:
        assert layer.precision is None, f"must NOT pin {layer.name}"
        assert layer.output_types == {}, f"must NOT set output type on {layer.name}"


def test_elementwise_and_unary_name_fallback_when_op_attribute_missing():
    trt = _fake_trt_module()
    f32 = lambda n: _FakeTensor(n, _FakeDataType.FLOAT)

    # Layers without .op attribute (simulating un-downcast ILayer)
    div_layer = _FakeLayer("/m/m1/model/decoder/Div", _FakeLayerType.ELEMENTWISE, [f32("a"), f32("b")], [f32("y")])
    sqrt_layer = _FakeLayer("/m/m2/Sqrt_1", _FakeLayerType.UNARY, [f32("x")], [f32("y")])
    add_layer = _FakeLayer("/m/m2/Add_1", _FakeLayerType.ELEMENTWISE, [f32("a"), f32("b")], [f32("y")])

    stats = tb.apply_fp32_precision_constraints(trt, _FakeNetwork([div_layer, sqrt_layer, add_layer]))
    assert stats["fp32_protected_layers"] == 2
    assert div_layer.precision == _FakeDataType.FLOAT
    assert sqrt_layer.precision == _FakeDataType.FLOAT
    assert add_layer.precision is None


# ── atomic build & cache validation tests ────────────────────────────────────

def test_build_engine_from_onnx_461c_default_native_fp16_policy(tmp_path, monkeypatch, caplog):
    """Default 461c-lighter build must use FP16 on, TF32 cleared, opt_level=1,
    workspace=384 MiB (with 96 MiB fallback/floor), 0 per-layer FP32 overrides,
    and explicit FP32 I/O."""
    import logging
    monkeypatch.delenv("VOP_TRT_OPT_LEVEL", raising=False)
    monkeypatch.delenv("VOP_TRT_WORKSPACE_MB", raising=False)
    monkeypatch.delenv("VOP_TRT_TF32", raising=False)
    monkeypatch.delenv("VOP_TRT_FP32_POLICY", raising=False)

    onnx_file = tmp_path / "detector.onnx"
    onnx_bytes = b"dummy-461c-onnx-content"
    onnx_file.write_bytes(onnx_bytes)
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
    engine_file = tmp_path / "detector.engine"

    recorded_ws = []
    recorded_set_flags = []
    recorded_cleared_flags = []
    recorded_opt = []
    plugins_inited = []
    built_layers = []

    class _FakeConfig:
        def __init__(self):
            self.builder_optimization_level = 3

        def set_memory_pool_limit(self, pool, size):
            recorded_ws.append(size)

        def set_flag(self, flag):
            recorded_set_flags.append(flag)

        def clear_flag(self, flag):
            recorded_cleared_flags.append(flag)

    class _FakeParser:
        def __init__(self, network, logger):
            self.num_errors = 0

        def parse_from_file(self, path):
            assert path == str(onnx_file)
            return True

    class _FakeBuilder:
        def __init__(self, logger):
            pass

        def create_network(self, flags):
            f32 = _FakeTensor("x", _FakeDataType.FLOAT)
            layer = _FakeLayer(
                "/decoder/decoder/layers.0/norm1/Pow",
                _FakeLayerType.ELEMENTWISE,
                [f32, f32],
                [f32],
                op=_FakeElemOp.POW,
            )
            built_layers.append(layer)
            return _FakeNetwork([layer])

        def create_builder_config(self):
            return _FakeConfig()

        def build_serialized_network(self, network, config):
            recorded_opt.append(config.builder_optimization_level)
            return bytearray(b"TRT10-461C-ENGINE-BYTES")

    fake_trt = _fake_trt_module()
    fake_trt.Logger = lambda level: None
    fake_trt.Logger.WARNING = 1
    fake_trt.Logger.INFO = 2
    fake_trt.init_libnvinfer_plugins = lambda logger, ns: plugins_inited.append(ns)
    fake_trt.Builder = _FakeBuilder
    fake_trt.OnnxParser = _FakeParser
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    with caplog.at_level(logging.INFO, logger=tb.log.name):
        meta = tb.build_engine_from_onnx(onnx_file, engine_file, onnx_sha256=onnx_sha, fp16=True)

    assert plugins_inited == [""]
    assert recorded_ws == [384 << 20]
    assert recorded_opt == [1]
    assert recorded_set_flags == ["FP16"]
    assert recorded_cleared_flags == ["TF32"]
    assert "PREFER_PRECISION_CONSTRAINTS" not in recorded_set_flags
    assert built_layers[0].precision is None
    assert built_layers[0].output_types == {}
    assert meta["requested_workspace_mb"] == 384
    assert meta["workspace_mb"] == 384
    assert meta["opt_level"] == 1
    assert meta["fp16"] is True
    assert meta["tf32"] is False
    assert meta["fp32_policy_version"] == "461c-fp16-native-v1"
    assert meta["fp32_protected_layers"] == 0
    assert any(
        "engine_bytes=23" in rec.message and "opt_level=1" in rec.message and "workspace_mb=384" in rec.message
        for rec in caplog.records
    )
    expected_digest = tb.compute_build_policy_digest(
        onnx_sha,
        "10.4.0.26",
        fp16=True,
        tf32=False,
        opt_level=1,
        workspace_mb=384,
        fp32_policy_version="461c-fp16-native-v1",
    )
    assert meta["policy_digest"] == expected_digest
    assert meta["onnx_sha256"] == onnx_sha
    assert meta["trt_version"] == "10.4.0.26"
    assert engine_file.read_bytes() == b"TRT10-461C-ENGINE-BYTES"

    # Cache validation passes on exact match (including policy digest), fails on mismatch or corruption
    assert tb.validate_engine_cache(
        engine_file, onnx_sha, "10.4.0.26", expected_policy_digest=expected_digest
    ) is not None
    assert tb.validate_engine_cache(
        engine_file, onnx_sha, "10.4.0.26", expected_policy_digest="deadbeefcafe"
    ) is None
    assert tb.validate_engine_cache(engine_file, "wrong-sha", "10.4.0.26") is None
    assert tb.validate_engine_cache(engine_file, onnx_sha, "8.5.2.2") is None

    engine_file.write_bytes(b"TRT10-461C-ENGINE-CORRP")  # same size, bad sha
    assert tb.validate_engine_cache(
        engine_file, onnx_sha, "10.4.0.26", expected_policy_digest=expected_digest, verify_sha256=True
    ) is None


def test_build_engine_from_onnx_workspace_fallback_and_legacy_fp32_policy(tmp_path, monkeypatch):
    """Explicit larger workspace falls back cleanly to 96 MiB floor; explicit
    legacy e864-fp32-v1 policy retains per-layer FP32 constraints."""
    onnx_file = tmp_path / "detector.onnx"
    onnx_bytes = b"dummy-legacy-onnx-content"
    onnx_file.write_bytes(onnx_bytes)
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
    engine_file = tmp_path / "detector.engine"

    recorded_ws = []
    recorded_flags = []
    recorded_cleared = []
    recorded_opt = []

    class _FakeConfig:
        def __init__(self):
            self.builder_optimization_level = 3

        def set_memory_pool_limit(self, pool, size):
            recorded_ws.append(size)

        def set_flag(self, flag):
            recorded_flags.append(flag)

        def clear_flag(self, flag):
            recorded_cleared.append(flag)

    class _FakeParser:
        def __init__(self, network, logger):
            self.num_errors = 0

        def parse_from_file(self, path):
            return True

    class _FakeBuilder:
        def __init__(self, logger):
            pass

        def create_network(self, flags):
            f32 = _FakeTensor("x", _FakeDataType.FLOAT)
            return _FakeNetwork([
                _FakeLayer("/m/m1/model/decoder/decoder/layers.0/norm1/Pow",
                           _FakeLayerType.ELEMENTWISE, [f32, f32], [f32], op=_FakeElemOp.POW)
            ])

        def create_builder_config(self):
            return _FakeConfig()

        def build_serialized_network(self, network, config):
            recorded_opt.append(config.builder_optimization_level)
            if len(recorded_ws) == 1:
                return None
            return bytearray(b"TRT10-FALLBACK-ENGINE-BYTES")

    fake_trt = _fake_trt_module()
    fake_trt.Logger = lambda level: None
    fake_trt.Logger.WARNING = 1
    fake_trt.Logger.INFO = 2
    fake_trt.Builder = _FakeBuilder
    fake_trt.OnnxParser = _FakeParser
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    meta = tb.build_engine_from_onnx(
        onnx_file,
        engine_file,
        onnx_sha256=onnx_sha,
        fp16=True,
        tf32=False,
        workspace_mb=256,
        opt_level=1,
        fp32_policy_version="e864-fp32-v1",
    )

    assert recorded_ws == [256 << 20, 96 << 20]
    assert recorded_opt == [1, 1]
    assert "FP16" in recorded_flags
    assert "PREFER_PRECISION_CONSTRAINTS" in recorded_flags
    assert "TF32" in recorded_cleared
    assert meta["requested_workspace_mb"] == 256
    assert meta["workspace_mb"] == 96
    assert meta["fp32_policy_version"] == "e864-fp32-v1"
    assert meta["fp32_protected_layers"] == 1


def test_policy_digest_changes_for_every_build_policy_knob(monkeypatch):
    monkeypatch.delenv("VOP_TRT_OPT_LEVEL", raising=False)
    monkeypatch.delenv("VOP_TRT_WORKSPACE_MB", raising=False)
    monkeypatch.delenv("VOP_TRT_TF32", raising=False)
    monkeypatch.delenv("VOP_TRT_FP32_POLICY", raising=False)

    assert tb.DEFAULT_OPT_LEVEL == 1
    assert tb.DEFAULT_WORKSPACE_MB == 384
    assert tb.FALLBACK_WORKSPACE_MB == 96
    assert tb.MIN_WORKSPACE_MB == 96
    assert tb.DEFAULT_TF32 is False
    assert tb.FP32_POLICY_VERSION == "461c-fp16-native-v1"

    base = tb.compute_build_policy_digest(
        "a" * 64, "10.4.0.26", fp16=True, tf32=False, opt_level=0, workspace_mb=96,
        fp32_policy_version="461c-fp16-native-v1",
    )
    assert len(base) == 12
    assert base != tb.compute_build_policy_digest(
        "b" * 64, "10.4.0.26", fp16=True, tf32=False, opt_level=0, workspace_mb=96,
        fp32_policy_version="461c-fp16-native-v1",
    )
    assert base != tb.compute_build_policy_digest(
        "a" * 64, "10.5.0.0", fp16=True, tf32=False, opt_level=0, workspace_mb=96,
        fp32_policy_version="461c-fp16-native-v1",
    )
    assert base != tb.compute_build_policy_digest(
        "a" * 64, "10.4.0.26", fp16=False, tf32=False, opt_level=0, workspace_mb=96,
        fp32_policy_version="461c-fp16-native-v1",
    )
    assert base != tb.compute_build_policy_digest(
        "a" * 64, "10.4.0.26", fp16=True, tf32=True, opt_level=0, workspace_mb=96,
        fp32_policy_version="461c-fp16-native-v1",
    )
    assert base != tb.compute_build_policy_digest(
        "a" * 64, "10.4.0.26", fp16=True, tf32=False, opt_level=1, workspace_mb=96,
        fp32_policy_version="461c-fp16-native-v1",
    )
    assert base != tb.compute_build_policy_digest(
        "a" * 64, "10.4.0.26", fp16=True, tf32=False, opt_level=0, workspace_mb=384,
        fp32_policy_version="461c-fp16-native-v1",
    )
    assert base != tb.compute_build_policy_digest(
        "a" * 64, "10.4.0.26", fp16=True, tf32=False, opt_level=0, workspace_mb=96,
        fp32_policy_version="e864-fp32-v1",
    )


# ── bundle & private LAN direct-connect tests ────────────────────────────────

def test_vop_jp61_bundle_points_to_461c_fp32_onnx_strictly_with_no_fallback():
    jp61 = md.VOP_MODEL_BUNDLES["jp61"]
    # Single immutable LAN URL string (no multi-source fallback to ModelScope/HF/old models)
    assert isinstance(jp61["base_url"], str)
    assert "172.28.4.81:34567" in jp61["base_url"]
    assert "vop-461c-fp32-20261227-09daf813" in jp61["base_url"]
    assert "714fffc9" not in jp61["base_url"]
    assert "e864" not in jp61["base_url"] and "f682" not in jp61["base_url"]
    assert set(jp61["files"].keys()) == {"detector.onnx", "vocab.json"}
    assert jp61["files"]["detector.onnx"]["size"] == 120084641
    assert jp61["files"]["detector.onnx"]["sha256"] == (
        "09daf813da9ea4870011040cae1783cba9315d77abf951549866a580de2f2199"
    )
    assert jp61["files"]["vocab.json"]["size"] == 3446
    assert jp61["files"]["vocab.json"]["sha256"] == (
        "d35a6672dbc5472d05dc70ee5973846b19517cf4ba2f10e80a483d69cacf133c"
    )
    assert md._is_private_or_loopback_url("http://172.28.4.81:34567/zengzhitao/embodied-ai/foo") is True
    assert md._is_private_or_loopback_url("http://127.0.0.1:8080/x") is True
    assert md._is_private_or_loopback_url("https://www.modelscope.cn/models/foo") is False


def test_vop_jp61_bundle_ignores_env_redirect_override(monkeypatch):
    """S2 regression: VOP_461C_MODEL_BASE_URL env var must NOT redirect vop/jp61."""
    import importlib

    expected_url = "http://172.28.4.81:34567/zengzhitao/embodied-ai/vop-461c-fp32-20261227-09daf813"
    monkeypatch.setenv("VOP_461C_MODEL_BASE_URL", "http://example.invalid/evil")
    reloaded = importlib.reload(md)
    try:
        assert reloaded.VOP_461C_BASE == expected_url
        assert reloaded.VOP_MODEL_BUNDLES["jp61"]["base_url"] == expected_url
    finally:
        monkeypatch.delenv("VOP_461C_MODEL_BASE_URL", raising=False)
        importlib.reload(md)


def test_builder_rejects_workspace_below_96mib_and_unknown_fp32_policy(monkeypatch):
    """M1 regression: workspace_mb < 96 MiB and unknown fp32_policy typos must
    fail fast across Python API, env vars, and CLI instead of writing misleading cache keys."""
    monkeypatch.delenv("VOP_TRT_WORKSPACE_MB", raising=False)
    monkeypatch.delenv("VOP_TRT_FP32_POLICY", raising=False)

    with pytest.raises(ValueError, match=">= 96"):
        tb.resolve_build_policy(workspace_mb=64)
    with pytest.raises(ValueError, match=">= 96"):
        tb.compute_build_policy_digest("a" * 64, "10.4.0.26", workspace_mb=64)

    monkeypatch.setenv("VOP_TRT_WORKSPACE_MB", "64")
    with pytest.raises(ValueError, match=">= 96"):
        tb.resolve_build_policy()
    monkeypatch.delenv("VOP_TRT_WORKSPACE_MB", raising=False)

    with pytest.raises(ValueError, match="Unknown fp32_policy_version"):
        tb.resolve_build_policy(fp32_policy_version="461c-fp16-typo")
    with pytest.raises(ValueError, match="Unknown fp32_policy_version"):
        tb.compute_build_policy_digest("a" * 64, "10.4.0.26", fp32_policy_version="e864-fp32-v2")

    monkeypatch.setenv("VOP_TRT_FP32_POLICY", "bogus-policy")
    with pytest.raises(ValueError, match="Unknown fp32_policy_version"):
        tb.resolve_build_policy()
    monkeypatch.delenv("VOP_TRT_FP32_POLICY", raising=False)

    # CLI must also reject <96 MiB and unknown --fp32-policy
    with pytest.raises(SystemExit):
        tb._parse_args(["--onnx", "a.onnx", "--engine", "a.engine", "--workspace-mb", "64"])
    with pytest.raises(SystemExit):
        tb._parse_args(["--onnx", "a.onnx", "--engine", "a.engine", "--fp32-policy", "bad-policy"])
