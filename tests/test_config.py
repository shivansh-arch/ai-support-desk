from app.config import build_model, load_settings


def test_env_values_are_parsed_into_typed_settings(monkeypatch):
    monkeypatch.setenv("USE_DENSE", "0")
    monkeypatch.setenv("LLM_TEMPERATURE", "none")
    monkeypatch.setenv("REFUND_REVIEW_LIMIT", "250")
    monkeypatch.setenv("CORS_ORIGINS", "https://shop.example, https://www.shop.example")

    s = load_settings()

    assert s.use_dense is False
    assert s.llm_temperature is None
    assert s.refund_review_limit == 250.0
    assert s.cors_origins == ("https://shop.example", "https://www.shop.example")


def test_missing_key_or_model_means_offline_mode(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "gsk_test")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert build_model(load_settings()) is None


def test_key_and_model_build_a_client_for_the_configured_provider(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")

    model = build_model(load_settings())

    assert model.model == "some-model"
    assert str(model.client.base_url).startswith("https://api.groq.com/openai/v1")
