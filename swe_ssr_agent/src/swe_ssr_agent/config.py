from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DatasetConfig:
    source: str = "mock"
    name: str | None = None
    split: str = "test"
    path: str | None = None
    include_hints: bool = False
    repo_cache_dir: str = ".cache/repos"
    hf_cache_dir: str = ".cache/huggingface"


@dataclass
class ModelConfig:
    provider: str = "mock"
    model: str = "mock-deterministic"
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: str = "OPENAI_BASE_URL"
    temperature: float = 0.0
    max_tokens: int = 4096
    cache_dir: str | None = ".cache/model"
    retries: int = 3


@dataclass
class RetrievalConfig:
    max_files: int = 12
    max_snippet_chars: int = 4000


@dataclass
class SSRConfig:
    k_iterations: int = 1
    m_resolves: int = 3
    confidence_mode: str = "heuristic"
    confidence_threshold: float = 0.62
    include_patch_in_resolve_context: bool = False
    compare_both_patches: bool = True
    refine_all_low_confidence: bool = False
    random_seed: int = 0


@dataclass
class ExecutionConfig:
    mode: str = "docker"
    timeout_seconds: int = 900
    allow_network: bool = False
    run_fail_to_pass: bool = True
    run_pass_to_pass: bool = True
    local_setup_command: str | None = None
    local_setup_timeout_seconds: int | None = None


@dataclass
class RunConfig:
    run_name: str = "run"
    seed: int = 0
    output_dir: str = "outputs"
    max_instances: int | None = None
    sample_instances: int | None = None
    method: str = "direct"
    methods: list[str] = field(default_factory=list)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ssr: SSRConfig = field(default_factory=SSRConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        expanded = _expand_env(data)
        return cls(
            run_name=expanded.get("run_name", "run"),
            seed=int(expanded.get("seed", 0)),
            output_dir=expanded.get("output_dir", "outputs"),
            max_instances=expanded.get("max_instances"),
            sample_instances=expanded.get("sample_instances"),
            method=expanded.get("method", "direct"),
            methods=list(expanded.get("methods", []) or []),
            dataset=DatasetConfig(**(expanded.get("dataset") or {})),
            model=ModelConfig(**(expanded.get("model") or {})),
            retrieval=RetrievalConfig(**(expanded.get("retrieval") or {})),
            ssr=SSRConfig(**(expanded.get("ssr") or {})),
            execution=ExecutionConfig(**(expanded.get("execution") or {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "seed": self.seed,
            "output_dir": self.output_dir,
            "max_instances": self.max_instances,
            "sample_instances": self.sample_instances,
            "method": self.method,
            "methods": self.methods,
            "dataset": self.dataset.__dict__,
            "model": self.model.__dict__,
            "retrieval": self.retrieval.__dict__,
            "ssr": self.ssr.__dict__,
            "execution": self.execution.__dict__,
        }


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        env_name = value[2:-1]
        return os.environ.get(env_name, value)
    return value


def load_config(path: str | Path) -> RunConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return RunConfig.from_dict(data)


def method_list(config: RunConfig) -> list[str]:
    return config.methods or [config.method]
