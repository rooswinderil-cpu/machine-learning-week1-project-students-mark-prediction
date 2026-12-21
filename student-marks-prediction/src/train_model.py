"""Cleans and explores the data, trains, evaluates and saves the model."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CHARTS = ROOT / "results" / "charts"

df = pd.read_csv(ROOT / "data" / "student_data.csv")
print("Missing:", df.isna().sum().sum(), "Duplicates:", df.duplicated().sum())
df = df.dropna().drop_duplicates()
df = df[df.study_hours.between(0, 10) & df.attendance.between(0, 100)
        & df.final_marks.between(0, 100)]
print(df.describe().round(2))

plt.scatter(df.study_hours, df.final_marks, s=10)
plt.xlabel("Study hours"); plt.ylabel("Final marks")
plt.savefig(CHARTS / "study_vs_marks.png"); plt.close()

corr = df.corr()
plt.figure(figsize=(8, 7))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr)), corr.columns)
for (i, j), v in np.ndenumerate(corr.values):
    plt.text(j, i, f"{v:.2f}", ha="center", va="center")
plt.tight_layout(); plt.savefig(CHARTS / "correlation_heatmap.png"); plt.close()

X, y = df.drop(columns="final_marks"), df.final_marks
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {"Linear Regression": LinearRegression(),
          "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42)}
report = ["# Evaluation", "",
          "| Model | MAE | RMSE | Test R2 | Train R2 |", "|---|---|---|---|---|"]
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict(X_test).clip(0, 100)
    report.append(f"| {name} | {mean_absolute_error(y_test, p):.2f} | "
                  f"{mean_squared_error(y_test, p) ** 0.5:.2f} | {r2_score(y_test, p):.3f} | "
                  f"{m.score(X_train, y_train):.3f} |")

model = models["Linear Regression"]
pred = model.predict(X_test).clip(0, 100)
plt.scatter(y_test, pred, s=14); plt.plot([0, 100], [0, 100], "r--")
plt.xlabel("Actual marks"); plt.ylabel("Predicted marks")
plt.savefig(CHARTS / "actual_vs_predicted.png"); plt.close()

report += ["", "## Effect of removing one feature (Linear Regression)", ""]
for col in X.columns:
    m = LinearRegression().fit(X_train.drop(columns=col), y_train)
    report.append(f"- Without {col}: test R2 = {m.score(X_test.drop(columns=col), y_test):.3f}")

joblib.dump(model, ROOT / "models" / "marks_model.pkl")
(ROOT / "results" / "evaluation.md").write_text("\n".join(report) + "\n")
print("\n".join(report))
