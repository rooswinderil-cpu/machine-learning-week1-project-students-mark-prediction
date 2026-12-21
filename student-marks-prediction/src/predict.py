"""Predicts marks for a new student."""
from pathlib import Path
import joblib
import pandas as pd

MODEL = Path(__file__).resolve().parents[1] / "models" / "marks_model.pkl"
LIMITS = {"study_hours": (0, 10), "attendance": (0, 100), "previous_marks": (0, 100),
          "sleep_hours": (0, 12), "assignments_completed": (0, 10)}
DISCLAIMER = ("This is an estimate based on sample data, "
              "not a guarantee of actual results.")

def predict(values):
    clean = {}
    for name, (low, high) in LIMITS.items():
        raw = str(values.get(name, "")).strip()
        if not raw:
            raise ValueError("Please enter all values.")
        try:
            number = float(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number.")
        if not low <= number <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")
        clean[name] = number
    mark = joblib.load(MODEL).predict(pd.DataFrame([clean]))[0]
    return round(float(min(max(mark, 0), 100)), 1)

if __name__ == "__main__":
    answers = {n: input(f"{n} ({lo}-{hi}): ") for n, (lo, hi) in LIMITS.items()}
    try:
        print("Predicted marks:", predict(answers))
        print(DISCLAIMER)
    except ValueError as error:
        print("Error:", error)
