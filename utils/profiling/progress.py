"""Parent-process progress for long, sometimes blocking profiling stages.
Helps with having some console outputs during execution of long, time-consuming operations.
"""

from contextlib import contextmanager
from threading import Event, Lock, Thread
from time import monotonic

HEARTBEAT_SECONDS = 30


@contextmanager
def stage(label, activity):
    """Print stage boundaries and elapsed time, even during a single blocking call.

    Call update(detail) as counters advance. announce=True also prints immediately,
    for example when a worker has committed a source shard.
    """
    start = monotonic()
    detail = ""
    last_update = start
    lock = Lock()
    stop = Event()

    def log(message):
        print(f"[{label}] {message}", flush=True)

    def update(message, *, announce=False):
        nonlocal detail, last_update
        with lock:
            detail = message
            last_update = monotonic()
            if announce:
                log(message)

    def heartbeat():
        while not stop.wait(HEARTBEAT_SECONDS):
            with lock:
                now = monotonic()
                status = f" | {detail} | last update {now - last_update:.0f}s ago" if detail else ""
                log(f"{activity} | elapsed {now - start:.0f}s{status}")

    log(activity)
    thread = Thread(target=heartbeat, name="profile-heartbeat", daemon=True)
    thread.start()
    try:
        yield update
    except BaseException:
        stop.set()
        thread.join()
        log(f"{activity} interrupted after {monotonic() - start:.1f}s")
        raise
    else:
        stop.set()
        thread.join()
        log(
            f"{activity} complete in {monotonic() - start:.1f}s"
            + (f" | {detail}" if detail else "")
        )
