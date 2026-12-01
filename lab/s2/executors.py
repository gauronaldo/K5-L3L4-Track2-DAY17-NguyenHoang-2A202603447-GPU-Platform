"""Section 2 · ways to run N tasks.  YOU EDIT THIS FILE.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

Status:
    run_sequential   given
    run_threads      given
    run_processes    fixed: under `spawn` the callable is pickled to the child. A lambda
                     cannot be pickled (it has no importable qualified name), so we send the
                     module-level `fn` itself and unzip the argument tuples for `map`.
    run_async        bounded concurrency with asyncio.Semaphore, results kept in task order.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda t: fn(*t), tasks))


def run_processes(fn, tasks, n):
    if not tasks:
        return []
    # fn must be a top-level function (picklable by reference); each task tuple becomes
    # positional arguments through zip(*tasks). Executor.map keeps submission order.
    with ProcessPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, *zip(*tasks)))


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    sem = asyncio.Semaphore(max(1, n))

    async def one(t):
        async with sem:
            return await afn(*t)

    # gather returns results in the order of its arguments, not completion order.
    return await asyncio.gather(*(one(t) for t in tasks))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
