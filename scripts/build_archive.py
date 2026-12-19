"""Create a curated project ZIP without raw recordings, secrets, environments, or weights."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "artifacts" / "Voice_Clone_Studio.zip"


def iter_files(base: Path):
    for path in sorted(base.rglob("*")):
        if path.is_file() and not any(part in {"__pycache__", "node_modules", ".next", ".git"} for part in path.parts):
            if ".partial." in path.name or "async_probe" in path.name or path.name == "f5_metadata_absolute.csv" or path.suffix == ".pyc":
                continue
            yield path


def main() -> int:
    roots = [
        ".env.example", ".gitignore", "1_prepare_dataset.py", "2_train_model.py", "3_generate_voice.py",
        "4_api_server.py", "Dockerfile", "docker-compose.yml", "README.md",
        "backend", "configs", "docs", "tests", "scripts", "frontend/app", "frontend/lib",
    ]
    files = [
        "frontend/Dockerfile", "frontend/package.json", "frontend/package-lock.json", "frontend/next-env.d.ts",
        "frontend/tsconfig.json", "backend/requirements.txt",
        "F5-TTS/LICENSE", "F5-TTS/README.md", "F5-TTS/pyproject.toml",
        "F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt",
    ]
    members: dict[str, Path] = {}
    for relative in roots:
        base = ROOT / relative
        if base.is_file():
            members[relative.replace("\\", "/")] = base
        elif base.is_dir():
            for path in iter_files(base):
                members[path.relative_to(ROOT).as_posix()] = path
        else:
            print(f"Required archive path is missing: {relative}", file=sys.stderr)
            return 2
    for relative in files:
        path = ROOT / relative
        if not path.is_file():
            print(f"Required archive file is missing: {relative}", file=sys.stderr)
            return 2
        members[relative] = path
    for path in iter_files(ROOT / "F5-TTS" / "src"):
        members[path.relative_to(ROOT).as_posix()] = path
    for path in iter_files(ROOT / "artifacts"):
        if path == ARCHIVE or path.name.endswith(".tmp"):
            continue
        if path.relative_to(ROOT).as_posix().startswith("artifacts/dataset/") and "standardized_async_probe" in path.name:
            continue
        members[path.relative_to(ROOT).as_posix()] = path

    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    temp = ARCHIVE.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(members.items()):
            archive.write(path, name)
    with zipfile.ZipFile(temp, "r") as archive:
        bad_member = archive.testzip()
        if bad_member:
            temp.unlink(missing_ok=True)
            print(f"Archive verification failed at {bad_member}", file=sys.stderr)
            return 1
    temp.replace(ARCHIVE)
    print(f"Created {ARCHIVE} with {len(members)} files ({ARCHIVE.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
