"""The register issues serials from FIRST_ISSUED, above the numbers a development register already used, while
FIRST_SERIAL stays the validity rule; a serial already issued below the floor keeps its number."""
import hashlib

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("fastapi")
pytest.importorskip("rfc8785")

from khaos_attribution import registry as R  # noqa: E402
from khaos_attribution import translog as T  # noqa: E402
from register_service import FIRST_ISSUED  # noqa: E402
from register_service.store import Store, now_utc  # noqa: E402

EARLIER = [65536, 65537, 65538]


def _sha(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _store(tmp_path, earlier=()) -> Store:
    """A store with a log, holding a registered row and its admit for each serial in `earlier`."""
    store = Store(tmp_path / "register.sqlite3")
    store.log.signer = R.SigningKey.generate()
    with store._tx():
        store.log.remember_key_locked()
        store.log.genesis_locked()
        for serial in earlier:
            sha = _sha(f"earlier-{serial}")
            store.db.execute("INSERT INTO records (serial, record_sha256, machine_key_id, account_id, signed_json, counter_json,"
                             " state, published_at) VALUES (?, ?, 'k', 1, '{}', '{}', 'registered', 't')", (serial, sha))
            entry = T.make_entry("admit", serial=serial, record_sha256=sha)
            store.log._insert_leaf(T.jcs(entry), entry)
    return store


def _publish(store: Store, name: str) -> int:
    signed = {"record_sha256": _sha(name), "record": {"artist_id": name, "public_view": "model", "model": {"watermark_payload": 40}}}
    key = R.SigningKey.generate()
    serial, counter, already = store.register(signed, "k", 1, lambda n, at: R.countersign(signed, n, key, at or now_utc()))
    assert counter["serial"] == serial and not already
    return serial


def test_the_floor_is_above_the_validity_rule():
    """The floor is a service choice, never a change to which serials a client or a Space accepts."""
    assert R.FIRST_SERIAL == 65536 and FIRST_ISSUED == 100000


@pytest.mark.parametrize("earlier", [[], EARLIER], ids=["empty", "holding-65536-to-65538"])
def test_the_first_serial_issued_is_100000_and_earlier_serials_keep_their_numbers(tmp_path, earlier):
    store = _store(tmp_path, earlier)
    assert [_publish(store, "one"), _publish(store, "two")] == [FIRST_ISSUED, FIRST_ISSUED + 1]
    assert store.serials() == earlier + [FIRST_ISSUED, FIRST_ISSUED + 1]
    for serial in earlier:
        assert store.db.execute("SELECT record_sha256 FROM records WHERE serial = ?", (serial,)).fetchone()[0] == _sha(f"earlier-{serial}")


@pytest.mark.parametrize("earlier", [[], EARLIER], ids=["empty", "holding-65536-to-65538"])
def test_a_recovery_reserves_serials_at_or_above_the_floor(tmp_path, earlier):
    store = _store(tmp_path, earlier)
    with store._tx():
        held = store.log.reserve_locked(2, "a recovery lost entries whose kind is unknown")
    assert held == [FIRST_ISSUED, FIRST_ISSUED + 1]
    assert _publish(store, "after") == FIRST_ISSUED + 2, "a reserved serial is never issued again"


def test_a_recovery_above_the_floor_reserves_past_the_highest_serial(tmp_path):
    store = _store(tmp_path)
    issued = [_publish(store, f"r{n}") for n in range(3)]
    with store._tx():
        assert store.log.reserve_locked(1, "a recovery lost entries whose kind is unknown") == [issued[-1] + 1]


def test_a_reservation_below_the_floor_keeps_its_serial(tmp_path):
    """A serial a recovery reserved before the floor stays reserved for its holder; new serials start at the floor."""
    store = _store(tmp_path, EARLIER)
    with store._tx():
        store.db.execute("INSERT INTO log_reserved (serial, reason, reserved_at) VALUES (?, ?, ?)",
                         (65539, "a recovery lost entries whose kind is unknown", "t"))
    assert _publish(store, "after") == FIRST_ISSUED and store.reserved_serials() == [65539]
