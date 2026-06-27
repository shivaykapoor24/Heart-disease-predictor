"""
Input validation helpers.
Returns (is_valid: bool, error_message: str | None).
"""


def validate_inputs(
    age: int,
    resting_bp: int,
    cholesterol: int,
    max_hr: int,
    oldpeak: float,
) -> tuple[bool, str | None]:
    errors = []

    if not (18 <= age <= 100):
        errors.append("Age must be between 18 and 100.")

    if not (80 <= resting_bp <= 200):
        errors.append("Resting Blood Pressure must be between 80 and 200 mm Hg.")

    if cholesterol < 100:
        errors.append("Cholesterol seems too low (< 100 mg/dL). Please double-check.")

    if cholesterol > 600:
        errors.append("Cholesterol seems very high (> 600 mg/dL). Please double-check.")

    if not (60 <= max_hr <= 220):
        errors.append("Max Heart Rate must be between 60 and 220 bpm.")

    if not (0.0 <= oldpeak <= 6.0):
        errors.append("Oldpeak (ST Depression) must be between 0.0 and 6.0.")

    if errors:
        return False, "\n".join(f"• {e}" for e in errors)
    return True, None
