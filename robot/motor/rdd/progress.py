"""Progress of a long calculation, for the page: each step reports what it is doing, per thread.

    with progress.listen(callback):      # callback(stage, done, total): called from the calculation's own thread
        api.declarer_play(...)
    progress.report('double dummy', 400, 1000)      # in a step; silent when nobody listens

stream() runs a calculation in its own thread and yields NDJSON lines for a StreamingResponse:
{"p": {"stage": ..., "done": ..., "total": ...}} while it runs, then {"result": ...} or {"error": ..., "status": ...}.

Stop: cancel_all() (the page's Stop button, POST /api/cancel) stops every calculation that runs inside cancellable():
the next report() or check() in it raises Cancelled. A calculation started after the Stop runs normally.
"""
import contextlib, json, queue, threading, time

_TL = threading.local()
_EPOCH = [0]                                   # cancel_all() raises it; a calculation remembers it when it starts


class Cancelled(Exception):
    """The user pressed Stop."""


_HOOKS = []                                    # ook Stop voor rekenwerk buiten Python (rdd/rengine.py)


def on_cancel(f):
    if f not in _HOOKS:
        _HOOKS.append(f)


def cancel_all():
    _EPOCH[0] += 1
    for f in _HOOKS:
        try:
            f()
        except Exception:
            pass


def check():
    """Raise Cancelled when Stop was pressed after this calculation started (cheap; call it in long loops)."""
    e = getattr(_TL, 'epoch', None)
    if e is not None and e != _EPOCH[0]:
        raise Cancelled('afgebroken')


@contextlib.contextmanager
def cancellable():
    old = getattr(_TL, 'epoch', None); _TL.epoch = _EPOCH[0]
    try:
        yield
    finally:
        _TL.epoch = old


def report(stage, done=None, total=None):
    check()
    cb = getattr(_TL, 'cb', None)
    if cb is not None:
        try:
            cb(stage, done, total)
        except Exception:
            pass


@contextlib.contextmanager
def listen(cb):
    old = getattr(_TL, 'cb', None); _TL.cb = cb
    try:
        yield
    finally:
        _TL.cb = old


def stream(fn, on_error):
    """fn() -> result dict; on_error(exception) -> (message, status). Yields NDJSON lines, at most ~8 progress lines a
    second, the last progress line of a stage always."""
    q = queue.Queue(); last = [0.0, None]

    def cb(stage, done, total):
        now = time.time()
        if stage == last[1] and done is not None and total and done < total and now - last[0] < 0.12:
            return
        last[0], last[1] = now, stage
        q.put(('p', dict(stage=stage, done=done, total=total)))

    def work():
        try:
            with listen(cb), cancellable():
                q.put(('result', fn()))
        except Exception as e:
            msg, status = on_error(e)
            q.put(('error', dict(error=msg, status=status)))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        kind, val = item
        yield (json.dumps({kind: val} if kind != 'error' else val, default=float) + '\n').encode()
