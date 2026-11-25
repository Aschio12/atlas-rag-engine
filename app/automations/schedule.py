"""Five-field cron schedules: `minute hour day-of-month month day-of-week`.

Supports `*`, numbers, ranges (`1-5`), lists (`1,15`) and steps (`*/10`, `8-18/2`). Day of week is
0 to 7, where 0 and 7 are Sunday. As in cron, when both day fields are restricted a day matching
either one counts. Times are read in the schedule's time zone and returned in UTC.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

FIELDS = (("minute", 0, 59), ("hour", 0, 23), ("day", 1, 31), ("month", 1, 12), ("weekday", 0, 7))
MAX_STEPS = 200_000  # enough for any real schedule, and ends "31 February" instead of looping


@dataclass(frozen=True)
class Cron:
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0 = Sunday
    day_restricted: bool
    weekday_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        by_day = moment.day in self.days
        by_weekday = moment.isoweekday() % 7 in self.weekdays
        if self.day_restricted and self.weekday_restricted:
            return by_day or by_weekday
        return by_day and by_weekday


def _field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        base, slash, step_text = part.partition("/")
        try:
            step = int(step_text) if slash else 1
            if base == "*":
                start, end = low, high
            elif "-" in base:
                start, end = (int(v) for v in base.split("-", 1))
            else:
                start = int(base)
                end = high if slash else start
        except ValueError:
            raise ValueError(f"the {name} field {text!r} is not valid") from None
        if step < 1 or start > end or start < low or end > high:
            raise ValueError(f"the {name} field must stay between {low} and {high}")
        values.update(range(start, end + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> Cron:
    parts = expression.split()
    if len(parts) != 5:
        raise ValueError("a schedule has five fields: minute hour day month weekday")
    minutes, hours, days, months, weekdays = (
        _field(text, *spec) for text, spec in zip(parts, FIELDS, strict=True)
    )
    return Cron(
        minutes,
        hours,
        days,
        months,
        frozenset(d % 7 for d in weekdays),
        day_restricted=parts[2] != "*",
        weekday_restricted=parts[4] != "*",
    )


def zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"unknown time zone {name!r}") from None


def next_after(cron: Cron, after: datetime, tz: str = "UTC") -> datetime:
    """The first matching moment strictly after `after` (aware), in UTC."""
    info = zone(tz)
    t = after.astimezone(info).replace(tzinfo=None, second=0, microsecond=0) + timedelta(minutes=1)
    for _ in range(MAX_STEPS):
        if t.month not in cron.months:
            t = (t.replace(day=1, hour=0, minute=0) + timedelta(days=32)).replace(day=1)
        elif not cron.matches_day(t):
            t = t.replace(hour=0, minute=0) + timedelta(days=1)
        elif t.hour not in cron.hours:
            t = t.replace(minute=0) + timedelta(hours=1)
        elif t.minute not in cron.minutes:
            t += timedelta(minutes=1)
        else:
            moment = t.replace(tzinfo=info).astimezone(UTC)
            if moment > after:
                return moment
            t += timedelta(minutes=1)  # the repeated hour when clocks go back
    raise ValueError("this schedule never comes up")


def shortest_gap_s(cron: Cron, after: datetime, tz: str = "UTC", samples: int = 12) -> float:
    """The smallest time between the next few firings, to refuse schedules that are too eager."""
    moments = [next_after(cron, after, tz)]
    for _ in range(samples):
        moments.append(next_after(cron, moments[-1], tz))
    return min((b - a).total_seconds() for a, b in zip(moments, moments[1:], strict=False))
