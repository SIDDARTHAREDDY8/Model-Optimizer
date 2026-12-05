# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import tempfile
from pathlib import Path

import onnx
import pytest
from _test_utils.onnx.quantization.autotune import models as _test_models
from onnx import TensorProto, helper

import modelopt.onnx.quantization.autotune.__main__ as autotune_cli
import modelopt.onnx.quantization.autotune.workflows as workflows
from modelopt.onnx.quantization.autotune.autotuner import QDQAutotuner
from modelopt.onnx.quantization.autotune.common import Config
from modelopt.onnx.quantization.qdq_utils import (
    get_quantized_float_tensors,
    get_quantized_tensors,
)


def _save_checkpoint(model, state_path: Path, quant_type: str, baseline_ms: float = 1.0) -> bytes:
    autotuner = QDQAutotuner(model)
    autotuner.initialize(Config(default_quant_type=quant_type))
    autotuner.submit(baseline_ms)
    autotuner.save_state(str(state_path))
    return state_path.read_bytes()


@pytest.mark.parametrize(
    ("saved_type", "requested_type", "mode"),
    [
        ("int8", "fp8", "explicit_dir"),
        ("fp8", "int8", "explicit_state"),
        ("fp8", None, "auto_discovered_default"),
    ],
)
def test_workflow_rejects_incompatible_quant_type(
    monkeypatch, tmp_path, saved_type, requested_type, mode
):
    """Conflicting explicit or auto-discovered checkpoints fail without mutating checkpoint files."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    state = tmp_path / "autotuner_state.yaml"
    before = _save_checkpoint(simple_conv_model, state, saved_type)
    source = tmp_path / "source.onnx"
    onnx.save(simple_conv_model, source)
    mkdtemp_calls = []
    real_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        tempfile, "mkdtemp", lambda *a, **kw: mkdtemp_calls.append(1) or real_mkdtemp(*a, **kw)
    )

    out_arg = None if mode == "explicit_state" else tmp_path
    state_arg = str(state) if mode == "explicit_state" else None
    expected_req = requested_type or "int8"

    with pytest.raises(ValueError, match=rf"{saved_type}.*{expected_req}"):
        workflows.region_pattern_autotuning_workflow(
            str(source),
            out_arg,
            state_file=state_arg,
            num_schemes_per_region=1,
            quant_type=requested_type,
        )

    assert state.read_bytes() == before
    assert not (tmp_path / "optimized_final.onnx").exists()
    assert not mkdtemp_calls


@pytest.mark.parametrize(
    ("extra_args", "expected_rc"),
    [
        ([], 0),
        (["--quant_type", "int8"], 1),
    ],
    ids=["omitted_inherits_fp8", "explicit_int8_rejected"],
)
def test_cli_and_workflow_inherit_saved_type_when_explicit_state_omits_quant_type(
    monkeypatch, tmp_path, extra_args, expected_rc
):
    """CLI explicit --state_file inherits omitted --quant_type and rejects conflicting --quant_type."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    model_path = tmp_path / "model.onnx"
    onnx.save(simple_conv_model, model_path)
    state_path = tmp_path / "fp8_state.yaml"
    before = _save_checkpoint(simple_conv_model, state_path, "fp8", baseline_ms=0.8)
    out_dir = tmp_path / "resume_out"

    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 0.7)
    monkeypatch.setattr(autotune_cli, "init_benchmark_instance", lambda **kwargs: object())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "modelopt.onnx.quantization.autotune",
            "--onnx_path",
            str(model_path),
            "--output_dir",
            str(out_dir),
            "--state_file",
            str(state_path),
            "--schemes_per_region",
            "1",
            *extra_args,
        ],
    )

    assert autotune_cli.run_autotune() == expected_rc
    if expected_rc == 0:
        assert (out_dir / "optimized_final.onnx").exists()
        resumed = QDQAutotuner(simple_conv_model)
        resumed.initialize(Config())
        resumed.load_state(str(state_path))
        assert resumed.config.default_quant_type == "fp8"
    else:
        assert state_path.read_bytes() == before
        assert not (out_dir / "optimized_final.onnx").exists()


@pytest.mark.parametrize(
    ("saved_type", "requested_type", "expected_type"),
    [("int8", "fp8", "fp8"), ("fp8", None, "fp8")],
)
def test_workflow_transformed_resume_remeasures_baseline_and_resolves_type(
    monkeypatch, tmp_path, saved_type, requested_type, expected_type
):
    """Transformed resumes replace baseline timing and honor explicit or inherited quant_type."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    state_path = tmp_path / "saved_state.yaml"
    _save_checkpoint(simple_conv_model, state_path, saved_type, baseline_ms=0.5)
    measured = iter([1.25, 1.10, 1.05])
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: next(measured))

    autotuner = workflows.region_pattern_autotuning_workflow(
        simple_conv_model,
        output_dir=tmp_path / "transformed_out",
        state_file=str(state_path),
        num_schemes_per_region=1,
        quant_type=requested_type,
        model_transform=lambda m: m,
    )

    assert autotuner.config.default_quant_type == expected_type
    assert autotuner.baseline_latency_ms == pytest.approx(1.25)


def test_workflow_cleans_temporary_output_dir_when_omitted(monkeypatch, tmp_path):
    """Omitting output_dir allocates a temp workspace after validation and deletes it on exit."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    created_dirs = []
    real_mkdtemp = tempfile.mkdtemp

    def tracked_mkdtemp(*args, **kwargs):
        d = Path(real_mkdtemp(*args, **kwargs, dir=tmp_path))
        created_dirs.append(d)
        return str(d)

    monkeypatch.setattr(workflows.tempfile, "mkdtemp", tracked_mkdtemp)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    autotuner = workflows.region_pattern_autotuning_workflow(
        simple_conv_model,
        output_dir=None,
        state_file=None,
        num_schemes_per_region=1,
        quant_type="int8",
    )

    assert autotuner.config.default_quant_type == "int8"
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()


def test_qdq_baseline_import_recovers_insertion_points_from_ort_style_model():
    """Regression test for #3739: an ONNX Runtime QDQ baseline names Q/DQ
    outputs differently from the float graph (``c_QuantizeLinear_Output``),
    so importing the quantized-side names seeded empty schemes. The baseline
    import must map each Q/DQ site back to its float-side tensor name."""
    weight = helper.make_tensor("W", TensorProto.FLOAT, [4, 3, 3, 3], [0.1] * 108)
    float_graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "W"], ["c"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c"], ["r"]),
        ],
        "float",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("r", TensorProto.FLOAT, [1, 4, 8, 8])],
        [weight],
    )
    float_model = helper.make_model(float_graph, opset_imports=[helper.make_opsetid("", 17)])

    def _qdq_pair(name):
        scale = helper.make_tensor(f"{name}_scale", TensorProto.FLOAT, [], [0.1])
        zero_point = helper.make_tensor(f"{name}_zero_point", TensorProto.INT8, [], [0])
        nodes = [
            helper.make_node(
                "QuantizeLinear",
                [name, f"{name}_scale", f"{name}_zero_point"],
                [f"{name}_QuantizeLinear_Output"],
            ),
            helper.make_node(
                "DequantizeLinear",
                [f"{name}_QuantizeLinear_Output", f"{name}_scale", f"{name}_zero_point"],
                [f"{name}_DequantizeLinear_Output"],
            ),
        ]
        return nodes, [scale, zero_point]

    x_nodes, x_inits = _qdq_pair("x")
    c_nodes, c_inits = _qdq_pair("c")
    # Weight dequantization from a quantized initializer has no
    # QuantizeLinear, as in an ONNX Runtime QDQ model.
    w_scale = helper.make_tensor("W_scale", TensorProto.FLOAT, [], [0.1])
    w_zero_point = helper.make_tensor("W_zero_point", TensorProto.INT8, [], [0])
    w_quantized = helper.make_tensor("W_quantized", TensorProto.INT8, [4, 3, 3, 3], [1] * 108)
    baseline_graph = helper.make_graph(
        [
            *x_nodes,
            helper.make_node(
                "DequantizeLinear",
                ["W_quantized", "W_scale", "W_zero_point"],
                ["W_DequantizeLinear_Output"],
            ),
            helper.make_node(
                "Conv",
                ["x_DequantizeLinear_Output", "W_DequantizeLinear_Output"],
                ["c"],
                pads=[1, 1, 1, 1],
            ),
            *c_nodes,
            helper.make_node("Relu", ["c_DequantizeLinear_Output"], ["r"]),
        ],
        "baseline_qdq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("r", TensorProto.FLOAT, [1, 4, 8, 8])],
        [*x_inits, *c_inits, w_scale, w_zero_point, w_quantized],
    )
    baseline = helper.make_model(baseline_graph, opset_imports=[helper.make_opsetid("", 17)])

    # Quantized-side names match nothing in the float graph; float-side do.
    assert get_quantized_tensors(baseline) == {
        "x_QuantizeLinear_Output",
        "c_QuantizeLinear_Output",
        "W_quantized",
    }
    float_tensors = get_quantized_float_tensors(baseline)
    assert float_tensors == {"x", "c"}

    tuner = QDQAutotuner(float_model)
    tuner.initialize()
    tuner.import_insertion_points(float_tensors)
    imported_points = [
        len(scheme.node_inputs) + len(scheme.child_region_inputs) + len(scheme.region_outputs)
        for pattern_schemes in tuner.pattern_cache.pattern_schemes
        for scheme in pattern_schemes.schemes
    ]
    assert imported_points and max(imported_points) > 0
