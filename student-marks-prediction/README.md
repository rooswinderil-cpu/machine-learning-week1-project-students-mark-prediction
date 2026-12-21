# Student Marks Prediction
Estimates a student's final marks (0-100) from study hours, attendance, previous marks, sleep hours and assignments completed.

**Data:** 400 rows of synthetic sample data, not real students.

## How to run
    pip install -r requirements.txt
    python src/generate_data.py
    python src/train_model.py
    python src/predict.py
    streamlit run app.py      # optional

## Results
See `results/evaluation.md` and `results/charts/`. The data was generated mostly from a linear formula, so Linear Regression is expected to do well; real data would likely score lower.

## Disclaimer
Predictions are estimates, not guarantees. Use for learning and guidance only, never to judge or decide about a real student.
