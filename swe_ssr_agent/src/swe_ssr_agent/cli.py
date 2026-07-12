from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .baselines.direct_agent import DirectAgent
from .baselines.self_refine import SelfRefineAgent
from .config import RunConfig, load_config, method_list
from .dataset import load_instances
from .evaluation.report import generate_report, load_results
from .json_repair_pilot import aggregate_json_repair_runs, load_json_repair_pilot_config, run_json_repair_pilot
from .models import build_model_client
from .patching import changed_files, patch_size_lines
from .prompts import patch_repair_messages
from .repo_context import retrieve_context
from .repair_pilot import load_repair_pilot_config, run_repair_pilot
from .ssr.controller import SSRController, SSR_METHODS
from .ssr.schemas import extract_json
from .storage.sqlite_store import SQLiteStore
from .swebench_runner import SWEBenchRunner


BASELINE_METHODS = {"direct", "self_refine"}
ALL_METHODS = BASELINE_METHODS | SSR_METHODS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="swe_ssr_agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run one experiment method")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--method", choices=sorted(ALL_METHODS))
    run_parser.add_argument("--max-instances", type=int)
    run_parser.add_argument("--sample-instances", type=int, help="Randomly sample N instances before running")
    run_parser.add_argument("--seed", type=int, help="Override config seed for reproducible random sampling")

    ablate_parser = subparsers.add_parser("ablate", help="Run configured ablations")
    ablate_parser.add_argument("--config", required=True)
    ablate_parser.add_argument("--max-instances", type=int)
    ablate_parser.add_argument("--sample-instances", type=int, help="Randomly sample N instances before running")
    ablate_parser.add_argument("--seed", type=int, help="Override config seed for reproducible random sampling")

    report_parser = subparsers.add_parser("report", help="Regenerate reports for a run directory")
    report_parser.add_argument("--run-dir", required=True)

    eval_parser = subparsers.add_parser("eval", help="Evaluate a results.jsonl file")
    eval_parser.add_argument("--results", required=True)

    repair_pilot_parser = subparsers.add_parser("repair-pilot", help="Run the minimal SSR repair pilot")
    repair_pilot_parser.add_argument("--config", required=True)
    repair_pilot_parser.add_argument("--sample-size", type=int)
    repair_pilot_parser.add_argument("--seed", type=int)
    repair_pilot_parser.add_argument("--dataset")

    json_repair_parser = subparsers.add_parser(
        "json-repair-pilot",
        help="Run the controlled JSON config repair pilot",
    )
    json_repair_parser.add_argument("--config", required=True)
    json_repair_parser.add_argument("--sample-size", type=int)
    json_repair_parser.add_argument("--seed", type=int)
    json_repair_parser.add_argument("--output-dir")
    json_repair_parser.add_argument("--model-provider")
    json_repair_parser.add_argument("--model")
    json_repair_parser.add_argument("--cache-dir", help="Override model cache directory for this run")
    json_repair_parser.add_argument("--disable-cache", action="store_true", help="Disable model response caching")

    json_repair_aggregate_parser = subparsers.add_parser(
        "json-repair-aggregate",
        help="Aggregate JSON repair pilot results across run directories or results.jsonl files",
    )
    json_repair_aggregate_parser.add_argument("runs", nargs="+", help="Run directories, results.jsonl files, or glob patterns")
    json_repair_aggregate_parser.add_argument("--output-json", help="Optional path to write aggregate metrics")

    args = parser.parse_args(argv)
    if args.command == "run":
        config = load_config(args.config)
        if args.method:
            config.method = args.method
            config.methods = []
        if args.max_instances is not None:
            config.max_instances = args.max_instances
        if args.sample_instances is not None:
            config.sample_instances = args.sample_instances
        if args.seed is not None:
            config.seed = args.seed
            config.ssr.random_seed = args.seed
        run_experiment(config, methods=method_list(config))
    elif args.command == "ablate":
        config = load_config(args.config)
        if args.max_instances is not None:
            config.max_instances = args.max_instances
        if args.sample_instances is not None:
            config.sample_instances = args.sample_instances
        if args.seed is not None:
            config.seed = args.seed
            config.ssr.random_seed = args.seed
        run_experiment(config, methods=method_list(config))
    elif args.command == "report":
        run_dir = Path(args.run_dir)
        results = load_results(run_dir / "results.jsonl")
        metrics = generate_report(results, run_dir)
        print(json.dumps({"run_dir": str(run_dir), "summary_metrics": metrics}, indent=2, sort_keys=True))
    elif args.command == "eval":
        results_path = Path(args.results)
        results = load_results(results_path)
        metrics = generate_report(results, results_path.parent)
        print(json.dumps(metrics, indent=2, sort_keys=True))
    elif args.command == "repair-pilot":
        config = load_repair_pilot_config(args.config)
        if args.sample_size is not None:
            config.dataset.sample_size = args.sample_size
        if args.seed is not None:
            config.dataset.random_seed = args.seed
        if args.dataset:
            config.dataset.name = args.dataset
            config.dataset.source = None
            config.dataset.local_jsonl = None
        result = run_repair_pilot(config)
        print(json.dumps({"output_dir": result["output_dir"], "summary": result["summary"]}, indent=2, sort_keys=True))
    elif args.command == "json-repair-pilot":
        config = load_json_repair_pilot_config(args.config)
        if args.sample_size is not None:
            config.dataset.sample_size = args.sample_size
        if args.seed is not None:
            config.dataset.random_seed = args.seed
        if args.output_dir:
            config.output_dir = args.output_dir
        if args.model_provider:
            config.model.provider = args.model_provider
        if args.model:
            config.model.model = args.model
        if args.disable_cache:
            config.model.cache_dir = None
        elif args.cache_dir:
            config.model.cache_dir = args.cache_dir
        result = run_json_repair_pilot(config)
        print(json.dumps({"output_dir": result["output_dir"], "summary": result["summary"]}, indent=2, sort_keys=True))
    elif args.command == "json-repair-aggregate":
        metrics = aggregate_json_repair_runs(args.runs)
        if args.output_json:
            output_path = Path(args.output_json)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(metrics, indent=2, sort_keys=True))


def run_experiment(config: RunConfig, *, methods: list[str] | None = None) -> list[dict[str, Any]]:
    selected_methods = methods or method_list(config)
    unknown = [method for method in selected_methods if method not in ALL_METHODS]
    if unknown:
        raise ValueError(f"Unsupported methods: {unknown}")

    run_dir = _allocate_run_dir(Path(config.output_dir), config.run_name)
    run_id = run_dir.name
    print(f"Run directory: {run_dir}")
    store = SQLiteStore(run_dir, run_id, config.to_dict())
    model = build_model_client(config.model)
    runner = SWEBenchRunner(config.dataset, config.execution, run_dir)
    instances = load_instances(
        config.dataset,
        max_instances=config.max_instances,
        sample_instances=config.sample_instances,
        seed=config.seed,
    )
    print(f"Selected {len(instances)} instance(s)")
    results: list[dict[str, Any]] = []

    try:
        for instance in instances:
            repo_path = None
            if instance.source != "mock":
                repo_path = runner.checkout_base_for_context(instance)
            context = retrieve_context(instance, repo_path, config.retrieval)
            for method in selected_methods:
                start = time.time()
                before_calls = model.model_calls
                before_input = model.input_tokens
                before_output = model.output_tokens
                method_output = _run_method(method, model, config, instance, context)
                candidate_results = _execute_candidates(method, method_output, instance, runner, config, model, context)
                selected_result = _select_execution_result(method_output, candidate_results)
                selected_patch = (selected_result.get("patch_result") or {}).get("patch") or method_output.get("patch", "")
                files_modified = changed_files(selected_patch)
                elapsed = time.time() - start
                result = {
                    "run_id": run_id,
                    "instance_id": instance.instance_id,
                    "repo": instance.repo,
                    "base_commit": instance.base_commit,
                    "method": method,
                    "status": selected_result.get("status", "ERROR"),
                    "patch_status": selected_result.get("patch_status", "FAILED_PARSE"),
                    "fail_to_pass_success": selected_result.get("fail_to_pass_success", False),
                    "pass_to_pass_success": selected_result.get("pass_to_pass_success", False),
                    "test_runtime": selected_result.get("test_runtime", 0.0),
                    "wall_clock_time": elapsed,
                    "model_calls": model.model_calls - before_calls,
                    "input_tokens": model.input_tokens - before_input,
                    "output_tokens": model.output_tokens - before_output,
                    "estimated_cost": 0.0,
                    "patch_size_lines": patch_size_lines(selected_patch),
                    "files_modified_count": len(files_modified),
                    "complexity_delta": None,
                    "lint_delta": None,
                    "relevant_test_runtime_delta": None,
                    "regression_count": 0 if selected_result.get("pass_to_pass_success", False) else 1,
                    "refinement_iterations": config.ssr.k_iterations if method.startswith("ssr") else (1 if method == "self_refine" else 0),
                    "number_of_steps": method_output.get("ssr_metrics", {}).get("number_of_steps", 0),
                    "number_of_re_solves": method_output.get("ssr_metrics", {}).get("number_of_re_solves", 0),
                    "diagnosis": method_output.get("diagnosis", ""),
                    "test_plan": method_output.get("test_plan", []),
                    "selected_patch_label": method_output.get("selected_patch_label", "selected"),
                    "candidate_results": candidate_results,
                    "ssr_metrics": method_output.get("ssr_metrics", {}),
                }
                artifact_paths = _write_method_artifacts(store, instance.instance_id, method, method_output, candidate_results)
                result["artifact_paths"] = artifact_paths
                store.record_result(result)
                results.append(result)
                print(f"{instance.instance_id} {method}: {result['status']} ({result['patch_status']})")
        generate_report(results, run_dir, seed=config.seed)
    finally:
        store.close()
    print(f"Reports written to: {run_dir}")
    return results


def _run_method(method: str, model, config: RunConfig, instance, context) -> dict[str, Any]:
    if method == "direct":
        return DirectAgent(model, config.model).run(instance, context)
    if method == "self_refine":
        return SelfRefineAgent(model, config.model).run(instance, context)
    return SSRController(model, config.model, config.ssr).run(method, instance, context)


def _execute_candidates(
    method: str,
    method_output: dict[str, Any],
    instance,
    runner: SWEBenchRunner,
    config: RunConfig,
    model,
    context: dict[str, Any],
) -> dict[str, Any]:
    patches = method_output.get("candidate_patches", {})
    selected_pretest = method_output.get("artifacts", {}).get("selected_patch_label", method_output.get("selected_patch_label", "selected"))
    labels: list[str]
    if method.startswith("ssr") and config.ssr.compare_both_patches:
        labels = [label for label in ["original", "refined"] if label in patches]
        if selected_pretest not in labels and selected_pretest in patches:
            labels.append(selected_pretest)
    else:
        label = method_output.get("selected_patch_label", "selected")
        labels = [label if label in patches else "selected"]
    seen_patches: dict[str, str] = {}
    results: dict[str, Any] = {}
    repair_records: list[dict[str, Any]] = []
    repair_callback = _build_repair_callback(instance, context, model, config, repair_records)
    for label in labels:
        patch = patches.get(label) or method_output.get("patch", "")
        duplicate_of = next((seen_label for seen_label, seen_patch in seen_patches.items() if seen_patch == patch), None)
        if duplicate_of:
            results[label] = dict(results[duplicate_of])
            results[label]["label"] = label
            results[label]["duplicate_of"] = duplicate_of
            continue
        execution = runner.run_patch(instance, patch, label=label, repair_callback=repair_callback)
        results[label] = execution.to_dict()
        seen_patches[label] = patch
    if repair_records:
        method_output.setdefault("artifacts", {})["patch_repair"] = repair_records
    return results


def _build_repair_callback(instance, context: dict[str, Any], model, config: RunConfig, records: list[dict[str, Any]]):
    def repair(patch: str, error: str) -> str:
        messages = patch_repair_messages(instance, context, patch, error)
        completion = model.complete(
            messages,
            temperature=0.0,
            max_tokens=config.model.max_tokens,
            response_format="json_object",
        )
        records.append({"prompt": messages, "completion": completion, "input_patch": patch, "error": error})
        data = extract_json(completion)
        return str(data.get("patch", completion))

    return repair


def _select_execution_result(method_output: dict[str, Any], candidate_results: dict[str, Any]) -> dict[str, Any]:
    selected_pretest = method_output.get("artifacts", {}).get("selected_patch_label", method_output.get("selected_patch_label", "selected"))
    if selected_pretest in candidate_results:
        return candidate_results[selected_pretest]
    selected_label = method_output.get("selected_patch_label", "selected")
    if selected_label in candidate_results:
        return candidate_results[selected_label]
    if "selected" in candidate_results:
        return candidate_results["selected"]
    if candidate_results:
        return next(iter(candidate_results.values()))
    return {"status": "ERROR", "patch_status": "FAILED_PARSE"}


def _write_method_artifacts(
    store: SQLiteStore,
    instance_id: str,
    method: str,
    method_output: dict[str, Any],
    candidate_results: dict[str, Any],
) -> dict[str, str]:
    paths = {}
    for name, content in method_output.get("artifacts", {}).items():
        paths[name] = store.write_artifact(instance_id, method, name, content)
    for label, patch in method_output.get("candidate_patches", {}).items():
        paths[f"patch_{label}"] = store.write_artifact(instance_id, method, f"patch_{label}", patch)
    paths["candidate_results"] = store.write_artifact(instance_id, method, "candidate_results", candidate_results)
    return paths


def _allocate_run_dir(output_dir: Path, run_name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / run_name
    if not base.exists():
        base.mkdir(parents=True)
        return base
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = output_dir / f"{run_name}_{stamp}"
    counter = 1
    while candidate.exists():
        candidate = output_dir / f"{run_name}_{stamp}_{counter}"
        counter += 1
    candidate.mkdir(parents=True)
    return candidate


if __name__ == "__main__":
    main(sys.argv[1:])
