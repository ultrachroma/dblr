"""WP-08 acceptance tests. Default run: CPU-only, fake Fetcher, synthetic files in tmp_path. No network."""
import os
import time
import zipfile

import pytest

from app.contracts.datatypes import CancelToken
from app.contracts.deps import DepState, DependencyItem, Feature
from app.contracts.errors import ContractViolation, HashMismatchError, OperationCancelled
from app.fixtures import synthetic as S
from app.wp_deps import DependencyManagerImpl, load_manifest

FILE_SRC = {"kind": "gdrive_file", "id": "FAKE"}


def make_item(key, rel, nbytes, sha, features=(Feature.PROCESS,), source=None, bytes_=None):
    return DependencyItem(key=key, label=key, rel_path=rel, bytes=nbytes if bytes_ is None else bytes_, sha256=sha,
                          features=frozenset(features), source=source or dict(FILE_SRC))


class FakeFetcher:
    """Writes bytes given per key; records calls. Never touches the network."""

    def __init__(self, payloads=None, raise_cancel=False):
        self.payloads = payloads or {}
        self.calls = []
        self.raise_cancel = raise_cancel

    def fetch(self, source, dest_path, progress, cancel):
        self.calls.append(source)
        data = self.payloads[source.get("id") or source.get("member") or source["kind"]]
        if self.raise_cancel:
            with open(dest_path, "wb") as f:
                f.write(data[: len(data) // 2])
            raise OperationCancelled("cancelled mid-fetch")
        with open(dest_path, "wb") as f:
            f.write(data)


class CancelAfter(CancelToken):
    def __init__(self, n):
        self.n = n

    def is_cancelled(self):
        self.n -= 1
        return self.n < 0


# --- 1. tree classification -------------------------------------------------------------------
def test_tree_classification_100_percent(tmp_path):
    root = str(tmp_path / "repo")
    items, expected = [], {}
    for i in range(4):   # OK
        rel = f"w/ok{i}.bin"; n, sha = S.fake_weight_file(os.path.join(root, rel), 4096, seed=i)
        items.append(make_item(f"ok{i}", rel, n, sha)); expected[f"ok{i}"] = DepState.OK
    for i in range(3):   # MISSING
        items.append(make_item(f"miss{i}", f"w/miss{i}.bin", 4096, "0" * 64)); expected[f"miss{i}"] = DepState.MISSING
    for i in range(3):   # SIZE_MISMATCH
        rel = f"w/size{i}.bin"; S.fake_weight_file(os.path.join(root, rel), 1000, seed=10 + i)
        items.append(make_item(f"size{i}", rel, 4096, "0" * 64)); expected[f"size{i}"] = DepState.SIZE_MISMATCH
    mgr = DependencyManagerImpl(repo_root=root, items=items, fetcher=FakeFetcher())
    got = {s.item.key: s.state for s in mgr.check()}
    assert got == expected and len(got) == 10          # 10/10 = 100 %


def test_full_hash_finds_hash_mismatch(tmp_path):
    root = str(tmp_path / "repo")
    n, sha = S.fake_weight_file(os.path.join(root, "w/a.bin"), 4096, seed=1)
    S.fake_weight_file(os.path.join(root, "w/b.bin"), 4096, seed=2)   # same size, other bytes
    items = [make_item("a", "w/a.bin", n, sha), make_item("b", "w/b.bin", n, sha)]
    mgr = DependencyManagerImpl(repo_root=root, items=items, fetcher=FakeFetcher())
    assert [s.state for s in mgr.check()] == [DepState.OK, DepState.OK]        # startup: size only
    full = {s.item.key: s.state for s in mgr.check(full_hash=True)}
    assert full == {"a": DepState.VERIFIED, "b": DepState.HASH_MISMATCH}


# --- 2. wrong bytes rejected, existing file kept ----------------------------------------------
def test_wrong_bytes_rejected_existing_untouched(tmp_path):
    root = str(tmp_path / "repo")
    good = os.urandom(4096)
    import hashlib
    sha = hashlib.sha256(good).hexdigest()
    rel = "w/target.bin"
    target = os.path.join(root, rel)
    S.fake_weight_file(target, 4096, seed=5)
    before = open(target, "rb").read()
    fetcher = FakeFetcher({"FAKE": b"x" * 4096})          # right size, wrong hash
    mgr = DependencyManagerImpl(repo_root=root, items=[make_item("t", rel, 4096, sha)], fetcher=fetcher)
    with pytest.raises(HashMismatchError):
        mgr.redownload(["t"])
    assert open(target, "rb").read() == before             # pre-existing file byte-identical
    assert not os.path.exists(target + ".download")       # temp deleted


# --- 3. right bytes -> VERIFIED -----------------------------------------------------------------
def test_right_bytes_verified(tmp_path):
    root = str(tmp_path / "repo")
    import hashlib
    data = os.urandom(8192)
    sha = hashlib.sha256(data).hexdigest()
    rel = "w/new.bin"
    mgr = DependencyManagerImpl(repo_root=root, items=[make_item("n", rel, len(data), sha)],
                                fetcher=FakeFetcher({"FAKE": data}))
    out = mgr.redownload(["n"])
    assert out[0].state == DepState.VERIFIED
    target = os.path.join(root, rel)
    assert open(target, "rb").read() == data
    assert not os.path.exists(target + ".download")


# --- 4. zip source: archive hash + member hash ---------------------------------------------------
def _make_zip(path, member_name, member_bytes):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("checkpoints/" + member_name, member_bytes)
    return open(path, "rb").read()


def test_zip_member_verified(tmp_path):
    import hashlib
    member = os.urandom(6000)
    zip_path = str(tmp_path / "src.zip")
    zbytes = _make_zip(zip_path, "RealBlur_J.pth", member)
    src = {"kind": "gdrive_folder_zip", "folder_url": "https://example.invalid", "archive_name": "checkpoints.zip",
           "archive_bytes": len(zbytes), "archive_sha256": hashlib.sha256(zbytes).hexdigest(),
           "member": "RealBlur_J.pth"}
    root = str(tmp_path / "repo")
    item = make_item("z", "w/RealBlur_J.pth", len(member), hashlib.sha256(member).hexdigest(), source=src)
    mgr = DependencyManagerImpl(repo_root=root, items=[item], fetcher=FakeFetcher({"RealBlur_J.pth": zbytes}))
    out = mgr.redownload(["z"])
    assert out[0].state == DepState.VERIFIED
    assert open(os.path.join(root, "w/RealBlur_J.pth"), "rb").read() == member
    assert not os.path.exists(os.path.join(root, "w/RealBlur_J.pth.download"))


def test_zip_wrong_member_hash_rejected(tmp_path):
    import hashlib
    member = os.urandom(6000)
    zip_path = str(tmp_path / "src.zip")
    zbytes = _make_zip(zip_path, "RealBlur_J.pth", member)
    src = {"kind": "gdrive_folder_zip", "folder_url": "https://example.invalid", "archive_name": "checkpoints.zip",
           "archive_bytes": len(zbytes), "archive_sha256": hashlib.sha256(zbytes).hexdigest(),
           "member": "RealBlur_J.pth"}
    root = str(tmp_path / "repo")
    target = os.path.join(root, "w/RealBlur_J.pth")
    S.fake_weight_file(target, 6000, seed=9)
    before = open(target, "rb").read()
    wrong = hashlib.sha256(b"other").hexdigest()
    item = make_item("z", "w/RealBlur_J.pth", len(member), wrong, source=src)
    mgr = DependencyManagerImpl(repo_root=root, items=[item], fetcher=FakeFetcher({"RealBlur_J.pth": zbytes}))
    with pytest.raises(HashMismatchError):
        mgr.redownload(["z"])
    assert open(target, "rb").read() == before
    leftovers = [f for f in os.listdir(os.path.dirname(target)) if f.endswith(".download")]
    assert leftovers == []


# --- 5. cancel mid-fetch -------------------------------------------------------------------------
def test_cancel_mid_fetch_leaves_nothing(tmp_path):
    root = str(tmp_path / "repo")
    rel = "w/c.bin"
    mgr = DependencyManagerImpl(repo_root=root, items=[make_item("c", rel, 4096, "a" * 64)],
                                fetcher=FakeFetcher({"FAKE": b"y" * 4096}, raise_cancel=True))
    with pytest.raises(OperationCancelled):
        mgr.redownload(["c"], cancel=CancelAfter(10))
    d = os.path.dirname(os.path.join(root, rel))
    assert not os.path.exists(os.path.join(root, rel))
    assert [f for f in os.listdir(d) if f.endswith(".download")] == []


# --- 6. badge ------------------------------------------------------------------------------------
def test_badge_disables_features_and_sums_downloads(tmp_path):
    root = str(tmp_path / "repo")
    items = [
        make_item("proc_a", "p/a.bin", 1000, "0" * 64, features=(Feature.PROCESS,)),          # missing, downloadable
        make_item("proc_repo", "p/repo", None, None, features=(Feature.PROCESS,), source={"kind": "git", "url": "u", "commit": "c"}),
        make_item("face_a", "f/a.bin", 500, "0" * 64, features=(Feature.FACE_MASK,)),          # missing, downloadable
        make_item("face_none", "f/none.bin", 700, "0" * 64, features=(Feature.FACE_MASK,),
                  source={"kind": "none", "reason": "x"}),                                    # missing, not downloadable
        make_item("env", "e/python.exe", None, None, features=(Feature.PYTHON_ENV,), source={"kind": "none", "reason": "x"}),
    ]
    mgr = DependencyManagerImpl(repo_root=root, items=items, fetcher=FakeFetcher())
    b = mgr.badge(mgr.check())
    assert b.visible is True
    assert Feature.PROCESS in b.disabled_features and Feature.FACE_MASK in b.disabled_features
    assert Feature.PYTHON_ENV in b.disabled_features
    assert b.download_bytes == 1000 + 500                       # repo has no bytes; not-downloadable excluded
    # missing only face item -> only face_mask disabled
    face_only = [it for it in items if Feature.FACE_MASK in it.features]
    mgr2 = DependencyManagerImpl(repo_root=root, items=face_only, fetcher=FakeFetcher())
    b2 = mgr2.badge(mgr2.check())
    assert b2.disabled_features == frozenset({Feature.FACE_MASK})
    assert Feature.PROCESS not in b2.disabled_features


def test_badge_all_ok_not_visible(tmp_path):
    root = str(tmp_path / "repo")
    n, sha = S.fake_weight_file(os.path.join(root, "w/a.bin"), 2048, seed=3)
    mgr = DependencyManagerImpl(repo_root=root, items=[make_item("a", "w/a.bin", n, sha)], fetcher=FakeFetcher())
    b = mgr.badge(mgr.check())
    assert b.visible is False and b.problems == [] and b.download_bytes == 0


# --- misc contract checks --------------------------------------------------------------------------
def test_unknown_key_and_not_downloadable_do_not_fetch(tmp_path):
    root = str(tmp_path / "repo")
    fetcher = FakeFetcher()
    items = [make_item("env", "e/python.exe", None, None, source={"kind": "none", "reason": "x"})]
    mgr = DependencyManagerImpl(repo_root=root, items=items, fetcher=fetcher)
    assert mgr.redownload(["env"])[0].state == DepState.NOT_DOWNLOADABLE
    assert fetcher.calls == []
    with pytest.raises(ContractViolation):
        mgr.redownload(["nope"])


def test_real_manifest_loads_and_is_consistent():
    items, notes = load_manifest()
    keys = [it.key for it in items]
    assert len(keys) == len(set(keys)) and len(keys) >= 6
    for it in items:
        assert it.source.get("kind") in ("gdrive_file", "gdrive_folder_zip", "hf_file", "git", "none", "github_release")
        assert not os.path.isabs(it.rel_path)
        if it.source["kind"] == "none":
            assert it.source.get("reason")


# --- realdata (opt-in, read-only, no hashing) ------------------------------------------------------
@pytest.mark.realdata
def test_realdata_startup_check_under_one_second():
    from app.contracts import conventions
    root = os.environ.get("DEBLUR_REPO_ROOT", conventions.REPO_ROOT_DEFAULT)
    mgr = DependencyManagerImpl(repo_root=root)
    t0 = time.monotonic()
    statuses = mgr.check()
    elapsed = time.monotonic() - t0
    print(f"\nrealdata check elapsed {elapsed:.4f} s")
    for s in statuses:
        print(f"  {s.item.key}: {s.state.value} actual_bytes={s.actual_bytes} | {s.message}")
    assert elapsed < 1.0
    assert all(s.state != DepState.HASH_MISMATCH for s in statuses)
