"""ChromaDB-backed MemPalace collection adapter."""

import logging
import os
import sqlite3

import chromadb

from .base import BaseCollection

logger = logging.getLogger(__name__)


DEFAULT_HNSW_COLLECTION_METADATA = {
    "hnsw:space": "cosine",
    # Batch and sync settings to avoid capacity issues.
    # Keep these smaller than the HNSW internal capacity.
    "hnsw:batch_size": 500,
    "hnsw:sync_threshold": 500,
}


def get_hnsw_collection_metadata() -> dict:
    """Return standard HNSW metadata for all MemPalace collections."""
    return dict(DEFAULT_HNSW_COLLECTION_METADATA)


def warn_if_legacy_hnsw_metadata(
    *,
    logger_instance,
    palace_path: str,
    collection_name: str,
    collection,
    warned_collections: set,
):
    """Warn once when a collection's HNSW metadata does not match current defaults."""
    metadata = getattr(collection, "metadata", None) or {}
    expected = get_hnsw_collection_metadata()
    mismatches = {
        key: {"expected": value, "actual": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if not mismatches:
        return

    cache_key = (os.path.normpath(palace_path), collection_name)
    if cache_key in warned_collections:
        return

    warned_collections.add(cache_key)
    logger_instance.warning(
        "Detected legacy HNSW metadata for collection '%s' at '%s': %s. "
        "This can trigger index saturation errors (for example: 'Index with capacity 100 ...'). "
        "Run 'mempalace repair' to rebuild with current settings.",
        collection_name,
        palace_path,
        mismatches,
    )


def _fix_blob_seq_ids(palace_path: str):
    """Fix ChromaDB 0.6.x -> 1.5.x migration bug: BLOB seq_ids -> INTEGER.

    ChromaDB 0.6.x stored seq_id as big-endian 8-byte BLOBs. ChromaDB 1.5.x
    expects INTEGER. The auto-migration doesn't convert existing rows, causing
    the Rust compactor to crash with "mismatched types; Rust type u64 (as SQL
    type INTEGER) is not compatible with SQL type BLOB".

    Must run BEFORE PersistentClient is created (the compactor fires on init).
    """
    db_path = os.path.join(palace_path, "chroma.sqlite3")
    if not os.path.isfile(db_path):
        return
    try:
        with sqlite3.connect(db_path) as conn:
            for table in ("embeddings", "max_seq_id"):
                try:
                    rows = conn.execute(
                        f"SELECT rowid, seq_id FROM {table} WHERE typeof(seq_id) = 'blob'"
                    ).fetchall()
                except sqlite3.OperationalError:
                    continue
                if not rows:
                    continue
                updates = [(int.from_bytes(blob, byteorder="big"), rowid) for rowid, blob in rows]
                conn.executemany(f"UPDATE {table} SET seq_id = ? WHERE rowid = ?", updates)
                logger.info("Fixed %d BLOB seq_ids in %s", len(updates), table)
            conn.commit()
    except Exception:
        logger.exception("Could not fix BLOB seq_ids in %s", db_path)


class ChromaCollection(BaseCollection):
    """Thin adapter over a ChromaDB collection."""

    def __init__(self, collection):
        self._collection = collection

    def add(self, *, documents, ids, metadatas=None):
        self._collection.add(documents=documents, ids=ids, metadatas=metadatas)

    def upsert(self, *, documents, ids, metadatas=None):
        self._collection.upsert(documents=documents, ids=ids, metadatas=metadatas)

    def query(self, **kwargs):
        return self._collection.query(**kwargs)

    def get(self, **kwargs):
        return self._collection.get(**kwargs)

    def delete(self, **kwargs):
        self._collection.delete(**kwargs)

    def count(self):
        return self._collection.count()


class ChromaBackend:
    """Factory for MemPalace's default ChromaDB backend."""

    def __init__(self):
        self._warned_legacy_collections = set()

    def get_collection(self, palace_path: str, collection_name: str, create: bool = False):
        if not create and not os.path.isdir(palace_path):
            raise FileNotFoundError(palace_path)

        if create:
            os.makedirs(palace_path, exist_ok=True)
            try:
                os.chmod(palace_path, 0o700)
            except (OSError, NotImplementedError):
                pass

        _fix_blob_seq_ids(palace_path)
        client = chromadb.PersistentClient(path=palace_path)
        if create:
            collection = client.get_or_create_collection(
                collection_name, metadata=get_hnsw_collection_metadata()
            )
        else:
            collection = client.get_collection(collection_name)
        warn_if_legacy_hnsw_metadata(
            logger_instance=logger,
            palace_path=palace_path,
            collection_name=collection_name,
            collection=collection,
            warned_collections=self._warned_legacy_collections,
        )
        return ChromaCollection(collection)
