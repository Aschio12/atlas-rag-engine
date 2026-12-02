"""Rate limits, quotas and usage (Phase 10.2)."""

from app.core.limits import SlidingWindow


def test_the_window_slides():
    now = [100.0]
    window = SlidingWindow(clock=lambda: now[0])
    assert window.hit("a", 2) is None
    assert window.hit("a", 2) is None
    assert window.hit("a", 2) == 60
    assert window.hit("b", 2) is None  # its own count
    now[0] += 61
    assert window.hit("a", 2) is None
    assert window.hit("a", 0) is None  # 0 means no limit
