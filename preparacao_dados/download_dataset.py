"""Download the shared, preprocessed dataset from Google Drive when needed."""

import os
import tempfile
import zipfile
from pathlib import Path


DATASET_FILE_ID = "11ql_U0IcsF_BbMY3veG3mUR-nuHGQdfX"
DATASET_URL = f"https://drive.google.com/uc?id={DATASET_FILE_ID}"


def ensure_shared_dataset(dataset_path):
    """Return the shared ZIP path, downloading it only when it is absent."""
    dataset_path = Path(dataset_path)
    if dataset_path.is_file():
        return dataset_path
    if dataset_path.exists():
        raise ValueError(f"Dataset path exists but is not a file: {dataset_path}")

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{dataset_path.name}.",
        suffix=".part",
        dir=dataset_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        import gdown

        downloaded_path = gdown.download(
            DATASET_URL,
            output=str(temporary_path),
            quiet=False,
        )
        if downloaded_path is None or not temporary_path.is_file():
            raise RuntimeError(
                f"Could not download the shared dataset to {dataset_path}"
            )
        if not zipfile.is_zipfile(temporary_path):
            raise ValueError(
                "The downloaded Google Drive file is not a valid ZIP archive. "
                "Check that the file is shared with link access."
            )
        temporary_path.replace(dataset_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return dataset_path
