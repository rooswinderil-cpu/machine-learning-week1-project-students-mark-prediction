"""Creates a synthetic (sample) student dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(42)
n = 400

df = pd.DataFrame({
    "study_hours": rng.uniform(0, 10, n).round(1),
    "attendance": rng.uniform(40, 100, n).round(),
    "previous_marks": rng.uniform(30, 95, n).round(),
    "sleep_hours": rng.uniform(4, 9, n).round(1),
    "assignments_completed": rng.integers(0, 11, n),
})
marks = (2.8 * df.study_hours + 0.2 * df.attendance + 0.35 * df.previous_marks
         + 1.0 * df.sleep_hours + 0.8 * df.assignments_completed
         - 4 + rng.normal(0, 4, n))  # noise keeps it realistic
df["final_marks"] = marks.clip(0, 100).round()
df.to_csv(ROOT / "data" / "student_data.csv", index=False)
print(f"Saved {n} rows")
