"""In-memory HR system with made-up data. Nothing here touches a real system.

Rules live here, not in the prompt, so the model cannot talk its way past them.
Tests can inspect ``leave_requests`` and ``tickets`` to see what really happened.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta


class HRError(Exception):
    """A request that breaks a rule. The message is safe to show to the user."""


@dataclass
class Employee:
    name: str
    start_date: date
    leave_allowance: int


@dataclass
class LeaveRequest:
    id: str
    start: date
    end: date
    days: int
    status: str = "pending"


def working_days(start: date, end: date) -> int:
    """Count Monday to Friday, including both ends. Public holidays are not modelled."""
    return sum(
        (start + timedelta(days=i)).weekday() < 5 for i in range((end - start).days + 1)
    )


@dataclass
class HRStore:
    today: date = field(default_factory=date.today)
    employee: Employee = field(
        default_factory=lambda: Employee("Alex Morgan", date(2021, 6, 14), 25)
    )
    leave_requests: list[LeaveRequest] = field(default_factory=list)
    tickets: list[str] = field(default_factory=list)

    @property
    def active_requests(self) -> list[LeaveRequest]:
        return [r for r in self.leave_requests if r.status != "cancelled"]

    @property
    def leave_remaining(self) -> int:
        return self.employee.leave_allowance - sum(r.days for r in self.active_requests)

    @property
    def completed_years(self) -> int:
        start = self.employee.start_date
        before_anniversary = (self.today.month, self.today.day) < (start.month, start.day)
        return self.today.year - start.year - before_anniversary

    def company_notice_weeks(self) -> int:
        """Notice the company gives, from section 3 of the Notice Periods Policy.

        One week, then one week per completed year from two years' service, up to 12.
        """
        years = self.completed_years
        return 1 if years < 2 else min(years, 12)

    def request_leave(self, start: date, end: date) -> LeaveRequest:
        if end < start:
            raise HRError("The end date is before the start date.")
        if start < self.today:
            raise HRError("Leave cannot start in the past.")
        if (end - start).days > 366:
            raise HRError("A single request cannot be longer than a year.")
        days = working_days(start, end)
        if days == 0:
            raise HRError("Those dates contain no working days.")
        if days > self.leave_remaining:
            raise HRError(f"That needs {days} days but only {self.leave_remaining} remain.")
        for r in self.active_requests:
            if start <= r.end and end >= r.start:
                raise HRError(f"Those dates overlap request {r.id} ({r.start} to {r.end}).")
        request = LeaveRequest(f"LR-{len(self.leave_requests) + 1}", start, end, days)
        self.leave_requests.append(request)
        return request

    def cancel_leave(self, request_id: str) -> LeaveRequest:
        """Cancel a request. Repeating it is harmless, because models often repeat calls."""
        for r in self.leave_requests:
            if r.id == request_id.strip().upper():
                r.status = "cancelled"
                return r
        raise HRError(f"There is no leave request {request_id}.")

    def raise_ticket(self, summary: str) -> str:
        if not summary.strip():
            raise HRError("A ticket needs a summary.")
        self.tickets.append(summary.strip())
        return f"HR-{len(self.tickets)}"
