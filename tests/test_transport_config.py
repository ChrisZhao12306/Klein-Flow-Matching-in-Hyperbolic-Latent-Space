"""Exercise public configuration entry points without training or graph data."""
import ast
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from flow_klein.registry import DATASETS

ROOT = Path(__file__).resolve().parents[1]


def cli_json(script, arguments):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script)] + arguments,
                            cwd=str(ROOT), check=True, capture_output=True, text=True, timeout=30)
    return json.loads(result.stdout)


@pytest.mark.parametrize("dataset", list(DATASETS))
@pytest.mark.parametrize("mode", [None, "lorentz", "legacy"])
def test_training_cli_transport(dataset, mode):
    arguments = ["--dataset", dataset, "--device", "cpu", "--dry-run"]
    if mode is not None:
        arguments += ["--flow_ptransp", mode]
    parameters = cli_json("train.py", arguments)["parameters"]
    assert parameters["flow_ptransp"] == (mode or "lorentz")
    assert parameters["flow_integrator"] == "euler"


@pytest.mark.parametrize("dataset", list(DATASETS))
@pytest.mark.parametrize("flag,mode", [(None, None), ("--flow-ptransp", "legacy"),
                                      ("--flow_ptransp", "lorentz")])
def test_search_cli_transport(dataset, flag, mode):
    arguments = ["--dataset", dataset, "--device", "cpu", "--dry-run", "--num-experiments", "9"]
    if flag is not None:
        arguments += [flag, mode]
    payload = cli_json("hyperparam_search.py", arguments)
    if dataset in {"planar", "tree"}:
        assert {row["kind"] for row in payload["experiments"]} == {"baseline", "local", "random"}
        configurations = [row["config"] for row in payload["experiments"]]
    else:
        configurations = payload["configurations"]
    assert len(configurations) == 9
    assert all(config["flow_ptransp"] == (mode or "lorentz") for config in configurations)
    assert all(config["flow_integrator"] == "heun" for config in configurations)


@pytest.mark.parametrize("dataset", ["community", "ego", "grid", "imdbbinary", "mutag"])
def test_direct_random_search_defaults(dataset):
    module = import_module("flow_klein.experiments.search_" + dataset)
    assert module.FIXED_HYPERPARAMS["flow_ptransp"] == "lorentz"


@pytest.mark.parametrize("dataset", ["planar", "tree", "community_small", "ego_small"])
@pytest.mark.parametrize("mode", ["lorentz", "legacy"])
def test_search_training_and_result_record(dataset, mode, tmp_path):
    pipeline = "structural" if dataset in {"planar", "tree"} else "standard"
    module = import_module("flow_klein.experiments." + pipeline)
    spec = module.search_spec(dataset)
    options = module.build_parser(spec).parse_args(
        ["--device", "cpu", "--flow-ptransp", mode, "--num-experiments", "9"])
    options.log_dir = str(tmp_path)
    options.graph_save_path = str(tmp_path / "graphs")
    options.results_file = str(tmp_path / "results.txt")
    if pipeline == "structural":
        snapshot = deepcopy(module.baseline_snapshot(dataset))
        rows = module.generate_experiments(spec, options)
        assert module.baseline_snapshot(dataset) == snapshot
        configurations = [row["config"] for row in rows]
        from flow_klein.experiments.runtime import create_run
        manifest = create_run(spec, options, rows)
        saved = json.loads(Path(manifest["paths"]["manifest"]).read_text(encoding="utf8"))
        assert saved["options"]["flow_ptransp"] == mode
        assert all(row["config"]["flow_ptransp"] == mode for row in saved["experiments"])
        # Workers reconstruct this namespace and pass each saved config to _training_args.
        worker_options = SimpleNamespace(**saved["options"])
        worker_options.graph_save_path = options.graph_save_path
    else:
        configurations = [{**module.fixed_hyperparameters(spec, options), **config}
                          for config in module.generate_random_configs(spec.grid, 9)]
        worker_options = options
    for i, config in enumerate(configurations):
        args, fixed = module._training_args(spec, worker_options, config, i)
        assert args.flow_ptransp == fixed["flow_ptransp"] == config["flow_ptransp"] == mode
    metrics = ({"vun": 1.0, "average_ratio": 1.0, "frac_valid": 1.0} if pipeline == "structural"
               else {"avg_mmd": 0.1, "mmd_degree": 0.1, "mmd_clustering": 0.1, "mmd_orbit": 0.1})
    # Synthetic metrics only exercise serialization and command generation.
    result = dict(exp_id=0, config=configurations[0], metrics=metrics,
                  status="success", elapsed_time=0.0)
    module.save_results(spec, options, [result])
    saved_text = Path(options.results_file).read_text(encoding="utf8")
    assert saved_text.count("--flow_ptransp " + mode) >= 2


@pytest.mark.parametrize("pipeline", ["standard", "structural"])
def test_training_missing_field_fallback(pipeline):
    # Inspect the actual calls without importing DGL or any dataset dependency.
    source = (ROOT / "flow_klein" / "training" / (pipeline + ".py")).read_text(encoding="utf8")
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "getattr"
             and len(node.args) == 3 and isinstance(node.args[1], ast.Constant)
             and node.args[1].value == "flow_ptransp"]
    assert len(calls) == 1
    assert ast.literal_eval(calls[0].args[2]) == "lorentz"
