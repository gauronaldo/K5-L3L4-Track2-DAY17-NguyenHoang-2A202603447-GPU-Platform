"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """TODO (section 2, stage 6): scale on the work that is waiting, not on CPU.

    Things a good answer thinks about (no formula given on purpose):
      * how much work one worker clears per decision interval
      * workers that are still starting will help soon, but not now
      * a burst that lasts less than one cold start
      * scaling down too eagerly, then paying the cold start again
    """
    cap = max(obs.capacity, 1e-9)
    current = obs.ready + obs.starting

    # 1. Estimate the arrival rate. `running` is what was served this second; the change
    #    in the queue since the last decision is what arrived but was not served.
    prev_wait = mem.get("prev_wait", obs.waiting)
    prev_t = mem.get("prev_t", obs.t - DECIDE_EVERY)
    dt = max(1.0, obs.t - prev_t)
    lam_now = max(0.0, obs.running + (obs.waiting - prev_wait) / dt)
    # Smooth a little so one noisy second does not trigger a cold start.
    lam = mem.get("lam", lam_now)
    lam = 0.5 * lam + 0.5 * lam_now
    mem.update(prev_wait=obs.waiting, prev_t=obs.t, lam=lam)

    # 2. Workers needed to keep up with arrivals at target utilisation 0.8 (headroom for
    #    Poisson noise), plus enough to drain the current backlog in about half a cold start.
    #    Draining slower (one full cold start) left more late task-seconds in my sweeps.
    target_util = 0.8
    drain_s = max(0.5 * obs.cold_s, 2 * DECIDE_EVERY)
    need = (lam / target_util + obs.waiting / drain_s) / cap
    desired = math.ceil(need - 1e-9)

    # 3. Scale up: count starting workers as capacity already bought (no double counting).
    if desired > current:
        mem["last_up"] = obs.t
        return desired

    # 4. Scale down slowly: only after the lower recommendation has held for a window
    #    that grows with cold start (re-buying a worker costs cold_s worker-seconds), and
    #    never while a backlog is still waiting.
    hold = max(15.0, 0.5 * obs.cold_s)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= hold]
    if obs.waiting > cap * DECIDE_EVERY or obs.t - mem.get("last_up", -1e9) < hold:
        return current
    return max(d for _, d in hist)


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
