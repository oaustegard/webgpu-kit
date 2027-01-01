#!/usr/bin/env python3
"""Copy a pinned webgpu-kit release into a page's directory, and check such a copy.

    python3 vendor.py DEST --version v0.1.0      the release, downloaded from GitHub
    python3 vendor.py DEST                       this checkout (must sit on a release tag, clean)
    python3 vendor.py DEST --only kernels.js     only the modules named, plus the ones they import
    python3 vendor.py --check DEST               exit 1 unless DEST matches its lock

DEST is normally `<page dir>/webgpu-kit`, and the page's code imports `./webgpu-kit/runtime.js`. The
library's own layout is kept (train/ and onnx/ stay subdirectories), so imports between the modules need no
rewriting, and a site that copies the page directory takes the library with it.

The copy is pinned by `webgpu-kit.lock.json` in DEST: source, version tag, full commit sha and the
sha256 of every file. `--check` recomputes the hashes, so an edit to a vendored file fails it: change
a kernel here, release a new version, and vendor that. Stdlib only. The download goes through urllib,
so HTTPS_PROXY and SSL_CERT_FILE apply. This file runs on its own, so it also works fetched by URL:

    curl -sSfL https://raw.githubusercontent.com/oaustegard/webgpu-kit/v0.1.0/vendor.py | python3 - DEST --version v0.1.0
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import posixpath
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = "oaustegard/webgpu-kit"
HERE = Path(__file__).resolve().parent
# The library: every module a page may import. Tests, tooling and docs are not vendored.
MODULES = ["runtime.js", "kernels.js", "retrieval.js", "audio.js", "image.js", "wave.js", "columnar.js", "oscbank.js", "conflicts.js", "webkit.js", "train/spec.js", "train/kernels.js", "train/nce.js",
           "train/conv.js", "train/convnorm.js", "train/unet.js", "train/lpips.js", "train/mpgan.js", "onnx/onnx.js", "onnx/graph.js", "onnx/gpu.js"]
EXTRA = ["LICENSE"]
LOCK = "webgpu-kit.lock.json"
IMPORT = re.compile(r"""^\s*import\s[^"';]*?["'](\.{1,2}/[^"']+)["']""", re.M)
VERSION = re.compile(r"v\d+\.\d+\.\d+")
SHA = re.compile(r"[0-9a-f]{40}")


def sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def closure(only: list[str] | None, files: dict[str, bytes]) -> list[str]:
    """The modules named plus every library module they import, in MODULES order."""
    want, todo = set(), list(only or MODULES)
    while todo:
        m = todo.pop()
        if m not in MODULES:
            raise SystemExit(f"vendor: {m} is not a library module ({', '.join(MODULES)})")
        if m not in want:
            want.add(m)
            for spec in IMPORT.findall(files[m].decode()):
                todo.append(posixpath.normpath(posixpath.join(posixpath.dirname(m), spec)))
    return [m for m in MODULES if m in want]


def from_release(version: str) -> tuple[dict[str, bytes], str]:
    if not VERSION.fullmatch(version):
        raise SystemExit(f"vendor: {version!r} is not a release tag (vX.Y.Z)")
    url = f"https://codeload.github.com/{REPO}/tar.gz/refs/tags/{version}"
    with urllib.request.urlopen(url, timeout=60) as r:
        tf = tarfile.open(fileobj=io.BytesIO(r.read()))
    commit = tf.pax_headers.get("comment", "")  # git archive stores the commit sha here
    if not SHA.fullmatch(commit):
        raise SystemExit(f"vendor: no commit sha in {url}")
    files = {m.name.split("/", 1)[1]: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    return files, commit


def from_checkout() -> tuple[dict[str, bytes], str, str]:
    def git(*a):
        r = subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    commit, tag = git("rev-parse", "HEAD"), git("describe", "--tags", "--exact-match", "HEAD")
    if not commit or not tag or not VERSION.fullmatch(tag):
        raise SystemExit("vendor: this checkout is not on a release tag; pass --version vX.Y.Z")
    if git("status", "--porcelain", "--", *MODULES, *EXTRA):
        raise SystemExit("vendor: the library has uncommitted changes; a vendored copy is a release")
    return {f: (HERE / f).read_bytes() for f in MODULES + EXTRA}, commit, tag


def vendor(dest: Path, version: str | None, only: list[str] | None) -> dict:
    if version:
        files, commit = from_release(version)
    else:
        files, commit, version = from_checkout()
    keep = closure(only, files) + EXTRA
    if dest.exists():
        old = dest / LOCK
        if not old.is_file():
            raise SystemExit(f"vendor: {dest} exists and holds no {LOCK}; refusing to overwrite it")
        for f in json.loads(old.read_text())["files"]:
            (dest / f).unlink(missing_ok=True)
    lock = {"source": f"https://github.com/{REPO}", "version": version, "commit": commit, "files": {}}
    for f in keep:
        out = dest / f
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(files[f])
        lock["files"][f] = sha256(files[f])
    (dest / LOCK).write_text(json.dumps(lock, indent=1) + "\n")
    return lock


def check(dest: Path) -> list[str]:
    """What is wrong with a vendored copy; empty when every file matches its lock."""
    lf = dest / LOCK
    if not lf.is_file():
        return [f"{dest}: no {LOCK}"]
    try:
        lock = json.loads(lf.read_text())
        files = dict(lock["files"])
    except (ValueError, KeyError, TypeError) as e:
        return [f"{lf}: unreadable lock ({e})"]
    v = lock.get("version")
    errs = []
    if not VERSION.fullmatch(str(v)):
        errs.append(f"{lf}: version {v!r} is not a release tag")
    if not SHA.fullmatch(str(lock.get("commit"))):
        errs.append(f"{lf}: commit is not a full 40-character sha")
    for f, h in files.items():
        p = dest / f
        if not p.is_file():
            errs.append(f"{p}: in the lock, missing on disk")
        elif sha256(p.read_bytes()) != h:
            errs.append(f"{p}: differs from webgpu-kit {v}; change the kernel upstream and vendor a new release")
    for p in sorted(dest.rglob("*")):
        rel = p.relative_to(dest).as_posix()
        if p.is_file() and rel != LOCK and rel not in files:
            errs.append(f"{p}: not part of webgpu-kit {v}; page code goes outside the vendored directory")
    return errs


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dest", type=Path, help="target directory, normally <page dir>/webgpu-kit")
    ap.add_argument("--version", help="release tag to download, e.g. v0.1.0 (default: this checkout's tag)")
    ap.add_argument("--only", help="comma-separated modules, e.g. runtime.js,kernels.js (default: all)")
    ap.add_argument("--check", action="store_true", help="verify DEST against its lock; write nothing")
    a = ap.parse_args(argv)
    if a.check:
        errs = check(a.dest)
        for e in errs:
            print(f"FAIL {e}")
        print(f"ok: {a.dest} matches its lock" if not errs else f"{len(errs)} problem(s)")
        return 1 if errs else 0
    lock = vendor(a.dest, a.version, a.only.split(",") if a.only else None)
    print(f"vendored webgpu-kit {lock['version']} ({lock['commit'][:10]}) into {a.dest}: {', '.join(lock['files'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
