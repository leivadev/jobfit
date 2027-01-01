"""Rebuild the Job Metadata Artifact alone, leaving the Job Index in place.

For metadata changes that keep job text and row order, so nothing needs
re-embedding. The rebuilt file is compared with the one in R2 first, and only
uploaded with `--upload`:

    uv run python scripts/regenerate_metadata.py            # build and verify
    uv run python scripts/regenerate_metadata.py --upload   # then overwrite R2

The current Artifact is saved next to it as a backup (ADR-0006: R2 keeps none).
"""

import argparse
import io
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

# Imported first: puts `app/` on the path and loads `.env`.
from build_index import ARTIFACTS_DIR, build_metadata
from dataset import load_raw_jobs
from storage import upload_metadata

from backend.config import Settings
from backend.r2 import JOBS_METADATA_KEY, build_r2_client


def verify_metadata(current: pd.DataFrame, regenerated: pd.DataFrame) -> None:
    """Raise unless every current column, except `description`, is unchanged row for row."""
    if len(current) != len(regenerated):
        raise ValueError(f"row count changed: {len(current)} -> {len(regenerated)}")
    for column in current.columns.drop("description", errors="ignore"):
        if column not in regenerated:
            raise ValueError(f"column {column!r} is missing")
        if not current[column].equals(regenerated[column]):
            raise ValueError(f"column {column!r} changed")


def regenerate(
    df: pd.DataFrame,
    output_dir: Path,
    settings: Settings,
    client,
    upload: bool = False,
) -> Path:
    """Build, back up the current Artifact, verify against it, optionally upload."""
    response = client.get_object(Bucket=settings.r2_bucket_name, Key=JOBS_METADATA_KEY)
    current_bytes = response["Body"].read()

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_path = output_dir / f"jobs_metadata.backup-{timestamp}.parquet"
    backup_path.write_bytes(current_bytes)
    print(f"[regenerate_metadata] current Artifact saved to {backup_path}")

    metadata_path = output_dir / "jobs_metadata.parquet"
    build_metadata(df).to_parquet(metadata_path, index=False)
    # Compare what was written, so parquet round-tripping is covered too.
    current = pd.read_parquet(io.BytesIO(current_bytes))
    regenerated = pd.read_parquet(metadata_path)
    verify_metadata(current, regenerated)
    print(f"[regenerate_metadata] verified {len(regenerated)} rows: {metadata_path}")

    if upload:
        upload_metadata(client, settings, metadata_path)
        print("[regenerate_metadata] upload complete")
    else:
        print("[regenerate_metadata] not uploaded (pass --upload)")
    return metadata_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true", help="overwrite R2")
    args = parser.parse_args()

    settings = Settings()  # type: ignore[call-arg]
    regenerate(
        load_raw_jobs(),
        ARTIFACTS_DIR / "regenerated",
        settings,
        build_r2_client(settings),
        upload=args.upload,
    )


if __name__ == "__main__":
    main()
