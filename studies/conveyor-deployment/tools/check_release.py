"""Validate the independent study inventory with the Python standard library."""
import hashlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def check():
    expected = {}
    for record in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = record.split("  ", 1)
        file = ROOT / name
        if (name in expected or PurePosixPath(name).as_posix() != name
                or ROOT not in file.resolve().parents or file.is_symlink()):
            raise ValueError(f"Invalid inventory entry {name}")
        expected[name] = digest
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
              if p.is_file() and p != ROOT / "SHA256SUMS"
              and not set(p.relative_to(ROOT).parts) & {"__pycache__", ".git"}}
    if not expected or actual != set(expected):
        raise ValueError(f"File set differs {sorted(actual ^ set(expected))}")
    for name, digest in expected.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed file {name}")
    return len(expected)


if __name__ == "__main__":
    print(f"Verified {check()} study files.")
