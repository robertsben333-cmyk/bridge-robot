"""Ruime stapel voor de native rekencode (Rust-motor van Technisch afspelen, solver van Xue Hong).

Op Windows krijgt een thread standaard 1 à 2 MB stapel. De diepe zoektocht van rdd_engine (een niveau per gespeelde kaart)
met daaronder de recursieve double dummy-solver (frames van ongeveer 16 kB per kaart) past daar niet altijd in. Een
stapeloverloop in native code sluit het hele programma zonder foutmelding af. Daarom draait die code hier op threads
met een ruime stapel. Windows en Linux reserveren de ruimte alleen; ze vullen haar pas als ze echt nodig is.
"""
import threading

SIZE = 128 << 20                    # stapel voor een losse zoektocht (gereserveerd, niet meteen in gebruik);
                                    # Python op Windows weigert 256 MB en meer
_lock = threading.Lock()


class stack:
    """with stack(n): threads die binnen dit blok starten krijgen n bytes stapel (de instelling is voor het hele
    programma, dus één blok tegelijk)."""

    def __init__(self, size=SIZE):
        self.size = size

    def __enter__(self):
        _lock.acquire()
        try:
            size = self.size
            while True:
                try:
                    self.old = threading.stack_size(size)
                    break
                except ValueError:              # dit systeem staat deze maat niet toe: de helft, tot 8 MB
                    if size <= 8 << 20:
                        raise
                    size //= 2
        except BaseException:
            _lock.release(); raise
        return self

    def __exit__(self, *exc):
        try:
            threading.stack_size(self.old)
        finally:
            _lock.release()


def call(fn, *args, size=SIZE, name='rdd-bigstack'):
    """fn(*args) op een eigen thread met een ruime stapel; wacht erop en geeft de uitkomst of de uitzondering door."""
    box = {}

    def run():
        try:
            box['r'] = fn(*args)
        except BaseException as e:          # ook Cancelled en dergelijke: in de aanroepende thread opnieuw
            box['e'] = e

    with stack(size):
        t = threading.Thread(target=run, name=name, daemon=True)
        t.start()
    t.join()
    if 'e' in box:
        raise box['e']
    return box['r']
