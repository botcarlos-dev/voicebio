import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from voicebio import store


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "TEMPLATE_DIR", tmp_path / "templates")
    monkeypatch.setattr(store, "KEY_PATH", tmp_path / "keys" / "master.key")


def emb():
    e = np.random.default_rng(1).standard_normal(192).astype(np.float32)
    return e / np.linalg.norm(e)


def test_roundtrip():
    e = emb()
    store.save_template("alice", e)
    assert np.allclose(store.load_template("alice"), e)


def test_file_does_not_contain_plaintext():
    e = emb()
    p = store.save_template("alice", e)
    assert e.tobytes() not in p.read_bytes()


def test_tampering_is_detected():
    p = store.save_template("alice", emb())
    blob = bytearray(p.read_bytes())
    blob[20] ^= 0x01
    p.write_bytes(bytes(blob))
    with pytest.raises(InvalidTag):
        store.load_template("alice")


def test_swapping_files_between_users_fails():
    store.save_template("alice", emb())
    store.save_template("bob", emb())
    (store.TEMPLATE_DIR / "bob.enc").write_bytes((store.TEMPLATE_DIR / "alice.enc").read_bytes())
    with pytest.raises(InvalidTag):
        store.load_template("bob")


def test_path_traversal_rejected():
    with pytest.raises(ValueError):
        store.save_template("../../etc/passwd", emb())


def test_key_file_permissions():
    store.save_template("alice", emb())
    assert oct(store.KEY_PATH.stat().st_mode & 0o777) == "0o600"
