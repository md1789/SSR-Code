from swe_ssr_agent.config import ModelConfig, SSRConfig
from swe_ssr_agent.dataset import load_instances
from swe_ssr_agent.models import build_model_client
from swe_ssr_agent.repo_context import retrieve_context
from swe_ssr_agent.ssr.controller import SSRController
from swe_ssr_agent.config import DatasetConfig, RetrievalConfig


def test_mock_ssr_controller_end_to_end(tmp_path):
    model_config = ModelConfig(provider="mock", cache_dir=str(tmp_path / "cache"))
    ssr_config = SSRConfig(confidence_mode="heuristic", m_resolves=2, k_iterations=1)
    model = build_model_client(model_config)
    instance = load_instances(DatasetConfig(source="mock"), max_instances=1)[0]
    context = retrieve_context(instance, None, RetrievalConfig())

    output = SSRController(model, model_config, ssr_config).run("ssr_lin", instance, context)

    assert output["method"] == "ssr_lin"
    assert "original" in output["candidate_patches"]
    assert "refined" in output["candidate_patches"]
    assert output["artifacts"]["ssr_iteration_0"]["confidence_scores"]
    assert output["patch"].strip().startswith("diff --git")

