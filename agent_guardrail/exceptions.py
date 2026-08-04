class BudgetExceededError(Exception):
    """
    Raised when a guarded run hits its cost or step ceiling.

    Carries the partial RunReport so callers can inspect exactly what
    ran before the cap kicked in, or return a best-effort partial answer
    instead of failing hard.
    """

    def __init__(self, message: str, report):
        super().__init__(message)
        self.report = report
