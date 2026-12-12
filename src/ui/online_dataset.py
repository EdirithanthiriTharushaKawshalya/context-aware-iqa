"""Read the private Hub dataset inventory and decode individual files on demand."""
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from src.desktop.image_io import RAW, SUPPORTED, read_photo


DATASET_REPO = "TharushaKawshalya/context-aware-iqa-dataset"


def remote_inventory():
    from huggingface_hub import HfApi, RepoFile

    api = HfApi()
    revision = api.dataset_info(DATASET_REPO, token=True).sha
    entries = api.list_repo_tree(DATASET_REPO, recursive=True, revision=revision,
                                 repo_type="dataset", token=True)
    return revision, sorted(entry.path for entry in entries if isinstance(entry, RepoFile)
                            and PurePosixPath(entry.path).suffix.lower() in SUPPORTED | RAW)


def merge_remote_rows(paths, local_rows):
    local_by_path = {remote_key(row["file_path"]): row
                     for row in local_rows}
    rows = []
    for remote_path in paths:
        relative = remote_key(remote_path)
        parts = PurePosixPath(relative).parts
        row = local_by_path.get(relative)
        if row is None:
            synthetic = parts[:2] == ("data", "synthetic")
            row = {"image_id": relative, "file_path": remote_path,
                   "event_id": "synthetic_examples" if synthetic else parts[0] if len(parts) > 1 else "root_photos"}
        rows.append(dict(row, remote_path=remote_path))
    return sorted(rows, key=lambda row: row["event_id"] == "synthetic_examples")


def remote_key(file_path):
    return file_path.replace("\\", "/").removeprefix("data/raw/")


def download_remote_photo(remote_path, revision, path):
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers, get_session

    url = hf_hub_url(DATASET_REPO, remote_path, repo_type="dataset", revision=revision)
    headers = build_hf_headers(token=True)
    with get_session().stream("GET", url, headers=headers, follow_redirects=True, timeout=30.) as response:
        response.raise_for_status()
        with path.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=1024*1024):
                handle.write(chunk)


def read_remote_photo(remote_path, revision):
    with TemporaryDirectory(prefix="iqa-online-photo-") as directory:
        path = Path(directory) / PurePosixPath(remote_path).name
        download_remote_photo(remote_path, revision, path)
        return read_photo(path)
