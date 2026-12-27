from pathlib import Path

import pytest

from src.core.paths import DataPaths, resolve_subreddits_csv
from src.core.settings import (
    MODEL_REGISTRY,
    ConfigurationError,
    KaggleCredentials,
    ModalCredentials,
    RedditCredentials,
    Settings,
)


def test_settings_loads_project_config():
    settings = Settings.from_ini()
    assert settings.category == "all"
    assert settings.parquet_compression == "zstd"
    assert settings.device_type == "modal_auto"
    assert settings.model_name == "roberta"
    assert settings.comment_max_days == 30
    assert settings.sub_approve_point == 10000
    assert settings.comment_approve_point == 50
    assert settings.post_limit == 250
    assert settings.post_comment_approve_limit == 12
    assert settings.checkpoint_batch_size == 25
    assert settings.praw_replace_more_limit == 0
    assert settings.modal_gpu == "T4"
    assert settings.modal_batch_size == 128
    assert settings.modal_min_rows_fallback_cpu == 100
    assert settings.modal_max_delta_rows_per_run == 550000
    assert settings.modal_timeout_seconds == 1200
    assert settings.kaggle_min_rows_fallback_cpu == 100


def test_model_registry_uses_trained_multilingual_distilbert():
    assert MODEL_REGISTRY["distilbert"] == "tabularisai/multilingual-sentiment-analysis"
    assert (
        MODEL_REGISTRY["roberta"]
        == "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device_type": "tpu"},
        {"category": "mars"},
        {"model_name": "bert-random"},
        {"parquet_compression": "rar"},
        {"comment_max_days": 0},
        {"post_limit": 0},
        {"comment_link_limit": -2},
        {"checkpoint_batch_size": 0},
        {"max_retries": -1},
        {"retry_base_seconds": 0.0},
        {"kaggle_min_rows_fallback_cpu": -1},
        {"kaggle_timeout_minutes": 0},
        {"modal_app_name": "   "},
        {"modal_gpu": "V100"},
        {"modal_batch_size": 0},
        {"modal_min_rows_fallback_cpu": -1},
        {"modal_max_delta_rows_per_run": -1},
        {"modal_timeout_seconds": 10},
    ],
)
def test_settings_validation_rejects_invalid_values(kwargs):
    with pytest.raises(ConfigurationError):
        Settings(**kwargs)


def test_praw_replace_more_limit_maps_minus_one_to_none():
    assert Settings(comment_link_limit=-1).praw_replace_more_limit is None


def test_reddit_credentials_primary_and_fallback():
    primary = RedditCredentials.from_env(
        {
            "REDDIT_CLIENT_ID": "abc123",
            "REDDIT_CLIENT_SECRET": "sec456",
            "REDDIT_USER_AGENT": "MyApp/1.0 by u/dev",
        }
    )
    assert primary.client_id == "abc123"
    assert primary.client_secret == "sec456"

    fallback = RedditCredentials.from_env(
        {
            "CLIENT_ID": "old_id",
            "CLIENT_SECRET": "old_sec",
            "USER_AGENT": "Legacy/1.0 by u/dev",
        }
    )
    assert fallback.client_id == "old_id"


def test_reddit_credentials_rejects_placeholders_and_missing():
    with pytest.raises(ConfigurationError):
        RedditCredentials.from_env({})

    with pytest.raises(ConfigurationError):
        RedditCredentials.from_env(
            {
                "REDDIT_CLIENT_ID": "your_reddit_client_id_here",
                "REDDIT_CLIENT_SECRET": "sec456",
                "REDDIT_USER_AGENT": "MyApp/1.0 by u/dev",
            }
        )


def test_kaggle_credentials_supports_kgat_token_and_rejects_placeholder():
    creds = KaggleCredentials.from_env(
        {"KAGGLE_API_TOKEN": "KGAT_real_token_value", "KAGGLE_USERNAME": "demo_user"}
    )
    creds.validate()
    assert creds.api_token == "KGAT_real_token_value"
    assert creds.username == "demo_user"

    placeholder = KaggleCredentials.from_env(
        {"KAGGLE_API_TOKEN": "KGAT_your_kaggle_token_here"}
    )
    assert placeholder.api_token is None
    with pytest.raises(ConfigurationError):
        placeholder.validate()


def test_modal_credentials_validates_and_rejects_placeholders():
    creds = ModalCredentials.from_env(
        {
            "MODAL_TOKEN_ID": "ak-real-token-id",
            "MODAL_TOKEN_SECRET": "as-real-token-secret",
        }
    )
    creds.validate()
    assert creds.token_id == "ak-real-token-id"
    assert creds.token_secret == "as-real-token-secret"

    placeholder = ModalCredentials.from_env(
        {
            "MODAL_TOKEN_ID": "ak-your_modal_token_id_here",
            "MODAL_TOKEN_SECRET": "as-your_modal_token_secret_here",
        }
    )
    assert placeholder.token_id is None
    assert placeholder.token_secret is None
    with pytest.raises(ConfigurationError):
        placeholder.validate()

    with pytest.raises(ConfigurationError):
        ModalCredentials.from_env({"MODAL_TOKEN_ID": "ak-only-id"}).validate()


def test_credentials_handle_utf8_bom_crlf_and_surrounding_quotes():
    reddit_creds = RedditCredentials.from_env(
        {
            "\ufeffREDDIT_CLIENT_ID": "abc123\r\n",
            "REDDIT_CLIENT_SECRET": '"sec456"\r',
            "REDDIT_USER_AGENT": "'MyApp/1.0 by u/dev'",
        }
    )
    assert reddit_creds.client_id == "abc123"
    assert reddit_creds.client_secret == "sec456"
    assert reddit_creds.user_agent == "MyApp/1.0 by u/dev"

    modal_creds = ModalCredentials.from_env(
        {
            "\ufeffMODAL_TOKEN_ID": '"ak-real-id"\r\n',
            "MODAL_TOKEN_SECRET": "'as-real-secret'",
        }
    )
    modal_creds.validate()
    assert modal_creds.token_id == "ak-real-id"
    assert modal_creds.token_secret == "as-real-secret"


def test_data_paths_and_subreddits_seed_copy(tmp_path: Path):
    paths = DataPaths.from_root("data", project_root=tmp_path)
    paths.ensure_dirs()
    assert paths.bronze_comments.is_dir()
    assert paths.silver_comments_scored.is_dir()
    assert paths.gold_dir.is_dir()
    assert paths.checkpoints_dir.is_dir()
    assert paths.partition_dir(paths.bronze_posts, "2026-12-27") == (
        tmp_path / "data" / "bronze" / "posts" / "date=2026-12-27"
    )

    assets = tmp_path / "assets"
    assets.mkdir()
    template = assets / "subreddits.csv.template"
    template.write_text("subreddit,country,category\nfrance,France,europe\n", encoding="utf-8")

    resolved = resolve_subreddits_csv(project_root=tmp_path)
    assert resolved == assets / "subreddits.csv"
    assert resolved.read_text(encoding="utf-8") == template.read_text(encoding="utf-8")
    assert not list(assets.glob("*.tmp"))
