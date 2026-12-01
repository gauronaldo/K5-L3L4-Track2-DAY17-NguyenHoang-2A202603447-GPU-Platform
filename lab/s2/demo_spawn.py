"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.

Fix: with `spawn`, every child starts a fresh interpreter and re-imports this module to
find `square`. Module-level code therefore ran again in each child, so each child tried
to build its own pool while still bootstrapping (RuntimeError on Windows/macOS). Only the
definition of `square` belongs at module level; creating the pool is guarded by
`if __name__ == "__main__":`, which is False when the module is imported by a child.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


def main() -> None:
    mp.set_start_method("spawn", force=True)
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))


if __name__ == "__main__":
    main()
