import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from voicebio import store


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "TEMPLATE_DIR", tmp_path / "templates")
    monkeypatch.setattr(store, "KEY_PATH", tmp_path / "keys" / "master.key")
    monkeypatch.setattr(store, "PSEUDO_KEY_PATH", tmp_path / "keys" / "pseudo.key")


def emb(seed=1):
    e = np.random.default_rng(seed).standard_normal(192).astype(np.float32)
    return e / np.linalg.norm(e)


def test_roundtrip():
    e = emb()
    store.save_template("alice", e)
    assert np.allclose(store.load_template("alice"), e)


def test_file_does_not_contain_plaintext():
    e = emb()
    p = store.save_template("alice", e)
    assert e.tobytes() not in p.read_bytes()


def test_filename_does_not_reveal_user_id():
    p = store.save_template("alice", emb())
    assert "alice" not in p.name
    assert len(p.stem) == 64


def test_pseudonym_is_deterministic_and_case_insensitive():
    assert store.pseudonym("Alice") == store.pseudonym("alice")
    assert store.pseudonym("alice") != store.pseudonym("bob")


def test_pseudonym_depends_on_secret_key(tmp_path, monkeypatch):
    a = store.pseudonym("alice")
    monkeypatch.setattr(store, "PSEUDO_KEY_PATH", tmp_path / "other" / "pseudo.key")
    assert store.pseudonym("alice") != a


def test_tampering_is_detected():
    p = store.save_template("alice", emb())
    blob = bytearray(p.read_bytes())
    blob[20] ^= 0x01
    p.write_bytes(bytes(blob))
    with pytest.raises(InvalidTag):
        store.load_template("alice")


def test_swapping_files_between_users_fails():
    p_alice = store.save_template("alice", emb(1))
    p_bob = store.save_template("bob", emb(2))
    p_bob.write_bytes(p_alice.read_bytes())
    with pytest.raises(InvalidTag):
        store.load_template("bob")


def test_delete_removes_template():
    store.save_template("alice", emb())
    assert store.delete_template("alice") is True
    assert store.delete_template("alice") is False
    with pytest.raises(FileNotFoundError):
        store.load_template("alice")


def test_path_traversal_rejected():
    with pytest.raises(ValueError):
        store.save_template("../../etc/passwd", emb())


def test_keys_have_strict_permissions():
    store.save_template("alice", emb())
    for k in (store.KEY_PATH, store.PSEUDO_KEY_PATH):
        assert oct(k.stat().st_mode & 0o777) == "0o600"
