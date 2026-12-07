"""Download helpers with progress bars and SHA256 verification (CRT-Nodes AutoDL style)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    from tqdm.auto import tqdm as _Tqdm
except ImportError:
    _Tqdm = None


if _Tqdm is not None:

    class ExMRDownloadTqdm(_Tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = False
            kwargs.setdefault("file", sys.stdout)
            kwargs.setdefault("dynamic_ncols", True)
            kwargs.setdefault("mininterval", 0.25)
            kwargs.setdefault("maxinterval", 1.0)
            kwargs.setdefault("leave", True)
            super().__init__(*args, **kwargs)

else:
    ExMRDownloadTqdm = None


_HF_URL_RE = re.compile(
    r"^https?://huggingface\.co/(?:(spaces)/)?([^/]+/[^/]+)/(?:resolve|blob)/([^/]+)/(.+)$"
)


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | os.PathLike, expected: str | tuple[str, ...] | None) -> None:
    if not expected:
        return
    actual = sha256_file(path)
    accepted = expected if isinstance(expected, tuple) else (expected,)
    if actual not in accepted:
        raise RuntimeError(
            f"[CRT-ExMR AutoDL] SHA256 mismatch for {path}:\n"
            f"  expected: {' or '.join(accepted)}\n"
            f"  actual:   {actual}"
        )


def _hf_token(explicit_token: str | None = None) -> str | None:
    tok = (explicit_token or "").strip() or os.environ.get("HF_TOKEN") or ""
    if tok:
        return tok
    try:
        from huggingface_hub.utils import get_token

        return get_token()
    except Exception:
        return None


def download_hf_file(
    repo_id: str,
    filename: str,
    destination: str | os.PathLike,
    *,
    revision: str = "main",
    repo_type: str = "model",
    expected_sha256: str | tuple[str, ...] | None = None,
    hf_token: str | None = None,
    label: str | None = None,
    console_prefix: str = "CRT-ExMR AutoDL",
) -> str:
    """Download a file from Hugging Face Hub (model or space) atomically into `destination`."""
    dest = Path(destination)
    display = label or dest.name

    if dest.is_file() and dest.stat().st_size > 0:
        return str(dest)

    os.environ.pop("HF_HUB_DISABLE_XET", None)
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    dest.parent.mkdir(parents=True, exist_ok=True)
    token = _hf_token(hf_token) or True

    print(
        f"[{console_prefix}] Downloading (HF {repo_type}): {display} from {repo_id}@{revision[:12]}",
        flush=True,
    )
    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            repo_type=repo_type,
            token=token,
        )
    except GatedRepoError as exc:
        raise RuntimeError(
            f"[{console_prefix}] {repo_id} is gated on Hugging Face.\n"
            f"1. Request access at: https://huggingface.co/{repo_id}\n"
            "2. Create an access token at: https://huggingface.co/settings/tokens\n"
            "3. Paste it into the node's `hf_token` input, OR set env var `HF_TOKEN=hf_...`, "
            "OR run `hf auth login`.\n"
            "4. Re-run the workflow."
        ) from exc
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise RuntimeError(
                f"[{console_prefix}] Authentication required for {repo_id} (HTTP {status}).\n"
                f"Page: https://huggingface.co/{repo_id}\n"
                "Provide `hf_token`, set `HF_TOKEN`, or run `hf auth login`."
            ) from exc
        raise

    tmp_path = dest.with_name(f"{dest.name}.part")
    try:
        shutil.copyfile(cached, tmp_path)
        verify_sha256(tmp_path, expected_sha256)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[{console_prefix}] Complete: {display} ({size_mb:.1f} MiB)", flush=True)
    return str(dest)


def download_url_file(
    url: str,
    destination: str | os.PathLike,
    *,
    expected_sha256: str | tuple[str, ...] | None = None,
    label: str | None = None,
    console_prefix: str = "CRT-ExMR AutoDL",
    chunk_size: int = 1024 * 1024,
) -> str:
    """Download a direct HTTP/HTTPS file atomically with tqdm progress and optional SHA256 check."""
    dest = Path(destination)
    display = label or dest.name
    if dest.is_file() and dest.stat().st_size > 0:
        return str(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-ExMR-CRT/0.1"})

    print(f"[{console_prefix}] Downloading: {display}", flush=True)
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw_len = resp.headers.get("Content-Length")
            total = int(raw_len) if raw_len and raw_len.isdigit() else 0
            pbar = (
                ExMRDownloadTqdm(
                    total=total or None,
                    desc=display,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                )
                if ExMRDownloadTqdm is not None
                else None
            )
            try:
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if pbar is not None:
                            pbar.update(len(chunk))
            finally:
                if pbar is not None:
                    pbar.close()

        if total and downloaded != total:
            raise IOError(f"Incomplete download for {display}: {downloaded} / {total} bytes")
        verify_sha256(tmp_path, expected_sha256)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    print(f"[{console_prefix}] Complete: {display} ({downloaded / (1024 * 1024):.1f} MiB)", flush=True)
    return str(dest)
