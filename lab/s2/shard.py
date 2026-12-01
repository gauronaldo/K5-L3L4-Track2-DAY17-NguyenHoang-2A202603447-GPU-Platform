"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.

Two problems in the starter, fixed separately:
  1. shard_of used the built-in hash(). For str it is salted per interpreter
     (PYTHONHASHSEED), so under `spawn` each worker computed a different mapping:
     some parcels were kept by two workers, some by none. -> use a stable digest.
  2. shard_key used only the depot. 9/20 of parcels come from HCM, so one worker carried
     ~45 % of the load whatever the hash. -> key on the full parcel id, which is unique,
     so load spreads evenly (a parcel needs no locality with others of its depot here).
"""
from __future__ import annotations

import zlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # crc32 is deterministic across processes, machines and Python versions.
    return zlib.crc32(key.encode("utf-8")) % n
