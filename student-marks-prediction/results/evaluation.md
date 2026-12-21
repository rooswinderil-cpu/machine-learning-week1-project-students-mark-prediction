# Evaluation

| Model | MAE | RMSE | Test R2 | Train R2 |
|---|---|---|---|---|
| Linear Regression | 3.39 | 4.35 | 0.893 | 0.893 |
| Random Forest | 3.69 | 4.91 | 0.864 | 0.974 |

## Effect of removing one feature (Linear Regression)

- Without study_hours: test R2 = 0.484
- Without attendance: test R2 = 0.863
- Without previous_marks: test R2 = 0.652
- Without sleep_hours: test R2 = 0.880
- Without assignments_completed: test R2 = 0.854

## Test cases

| ID | Scenario | Output | Result |
|---|---|---|---|
| TC_PRED_01 | Typical: 7 h, 90% attendance | 73.1 | Pass |
| TC_PRED_02 | Example: 6 h, 85% attendance | 69.2 | Pass |
| TC_PRED_03 | 0 study hours | 53.4 | Pass |
| TC_PRED_04 | 10 study hours | 81.6 | Pass |
| TC_PRED_05 | Negative study hours | study_hours must be between 0 and 10. | Pass |
| TC_PRED_06 | Text input | study_hours must be a number. | Pass |
| TC_PRED_07 | Empty field | Please enter all values. | Pass |
