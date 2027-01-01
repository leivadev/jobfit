import io
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from build_index import build_metadata
from regenerate_metadata import regenerate
from test_build_metadata import _raw_rows

from backend.config import Settings

SETTINGS = Settings(
    r2_bucket_name="bucket",
    r2_account_id="account",
    r2_access_key_id="key",
    r2_secret_access_key="secret",
    r2_endpoint_url="https://example.invalid",
)


def _client_serving(metadata) -> MagicMock:
    buffer = io.BytesIO()
    metadata.to_parquet(buffer, index=False)
    client = MagicMock()
    client.get_object.return_value = {"Body": io.BytesIO(buffer.getvalue())}
    return client


def _current_artifact():
    return build_metadata(_raw_rows()).drop(columns="description")


def test_regenerate_uploads_only_metadata_when_asked(tmp_path):
    client = _client_serving(_current_artifact())

    path = regenerate(_raw_rows(), tmp_path, SETTINGS, client, upload=True)

    client.upload_file.assert_called_once_with(
        str(path), "bucket", "jobs_metadata.parquet"
    )


def test_regenerate_does_not_upload_by_default(tmp_path):
    client = _client_serving(_current_artifact())

    regenerate(_raw_rows(), tmp_path, SETTINGS, client)

    client.upload_file.assert_not_called()


@pytest.mark.parametrize(
    "current",
    [
        _current_artifact().iloc[::-1].reset_index(drop=True),
        _current_artifact().assign(job_text="something else"),
        _current_artifact().iloc[:1],
    ],
    ids=["row order", "job text", "row count"],
)
def test_regenerate_refuses_to_upload_over_a_different_artifact(tmp_path, current):
    client = _client_serving(current)

    with pytest.raises(ValueError):
        regenerate(_raw_rows(), tmp_path, SETTINGS, client, upload=True)

    client.upload_file.assert_not_called()
