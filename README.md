# EduGuard: Student Performance Prediction

EduGuard predicts whether a student is heading for **Distinction, Pass, Fail or Withdrawn** from everyday figures such as attendance, study hours, assignments and marks (any subject area), explains *why*, and builds a personal **14-day improvement roadmap**. It trains on a student table you provide (a CSV, for example from Kaggle) or on built-in demo data, and is served as a Flask web app with sign-in and three user roles.

## Features

| Area | What you get | Where |
|---|---|---|
| Data | Reads and validates your students CSV, adds derived indicators | `extract_features.py` |
| Models | Compares LightGBM, XGBoost, CatBoost, Random Forest, MLP (and Hist Gradient Boosting); keeps the best | `train.py` |
| Evaluation | Accuracy, weighted F1, recall, confusion matrix, per-outcome report, feature importance | `models/metrics.json`, Model page |
| Explanation | TreeSHAP when `shap` is installed, otherwise a SHAP-style occlusion method | `explain.py` |
| Roadmap | Personal 14-day plan with tick-off tasks | `roadmap.py` |
| Sign-in | Login, student self-registration, change password, forced change on first use | `app.py`, `security.py` |
| Roles | Student, Faculty, Admin with enforced permissions | `security.py` |
| Admin | User management, password reset, audit log, retrain from the browser | Users, Audit log, Model pages |
| Predictions | Single, batch CSV, history with filters, CSV export, PDF report | `app.py`, `report.py` |
| Interface | Responsive layout, light and dark theme, printable result page | `templates/`, `static/` |

## Quick start

```bash
pip install -r requirements.txt
python train.py --demo     # synthetic demo data; or: python train.py  (your own dataset/students.csv)
python app.py              # open http://127.0.0.1:5000
```

First sign-in: **admin / Admin@123**. You are asked to change it immediately. See `How_to_run.txt` for every step, including VS Code and Windows tips.

## Roles

| | Student | Faculty | Admin |
|---|:-:|:-:|:-:|
| Predict, see own results, PDF, 14-day plan | yes | yes | yes |
| See every student's predictions | no | yes | yes |
| Batch CSV prediction and history export | no | yes | yes |
| Analytics and Model pages | no | yes | yes |
| Users, audit log, train the model | no | no | yes |

Students register themselves. Faculty and admin accounts are created by an admin (Users page) or with `python manage.py create-user`.

## Security

- Passwords are hashed (PBKDF2-SHA256); they are never stored or logged in plain text.
- Every form is protected against cross-site request forgery. Sign-out is a POST.
- 5 failed sign-ins for one username in 10 minutes lock it for the rest of that window.
- Sessions last 8 hours, use HttpOnly and SameSite cookies, and an account an admin disables is signed out on its next request.
- Students can only open their own predictions; other people's IDs return "not found".
- CSV exports neutralise spreadsheet formulas. Uploads are limited to 10 MB and 5,000 rows.
- The audit log records sign-ins, failed attempts, predictions, downloads, account changes and retraining.
- The secret key is created on first run in `instance/secret.key`. Set `EDUGUARD_SECRET` to use your own.

**Before using real student data:** run behind HTTPS with a production server (for example gunicorn or waitress behind a reverse proxy), keep `instance/` and `database.db` private and backed up, and check with your institution's data-protection rules. `python app.py` is a development server.

## How the model is built

Every input on the Predict form is an everyday figure in plain words with its unit (v2.2): subject area (Computer Science & IT, Engineering, Business, Natural Sciences, Health & Medicine, Arts & Humanities, Social Sciences, Law, Education) and year of study; class attendance, self-study hours, online logins and paid work hours; assignments due, handed in and late, average assignment and test marks; failed subjects, qualification before the course and age. Ratios (completion rate, late share, overall marks) are computed for you.

To use your own data, put a `students.csv` in the `dataset` folder with those column names (see `Test_Folder/sample_batch.csv`) plus a `final_result` column, then run `python train.py`. If your dataset has different columns, send it over and the field list in `config.py` can be changed to match.

Note for upgraders: v2.2 replaced the OULAD-based inputs, so retrain and expect old saved predictions to say they were made with an older version.

- Data is split 70% train, 15% validation (pick the model) and 15% test (the reported numbers).

## Honest notes

- **Demo data is synthetic.** `--demo` makes invented students so everything runs without any download. Its accuracy says nothing about real performance, and the app shows a banner while a demo model is loaded.
- **Real results will differ.** Expect different accuracy and possibly a different best model on your real data.
- LightGBM, XGBoost, CatBoost and `shap` are used automatically when installed; otherwise the code falls back to scikit-learn models and the occlusion explanation.
- The 14-day roadmap is rule-based, driven by the student's indicators and the explanation. It does not call an external AI service.
- Tick marks on the roadmap are stored in the browser only.
- Predictions support teachers and students. They must never be the only basis for a decision about a student.

## Project structure

```
EduGuard/
  app.py                  Flask app: routes, roles, admin, retraining
  security.py             password hashing, CSRF, lockout, access control
  db.py                   SQLite schema, migrations, audit log
  config.py               paths, feature list, validation
  ui.py                   icons, logo, date helpers for templates
  manage.py               command-line account management
  extract_features.py     students CSV -> processed dataset
  make_demo_data.py       synthetic demo students
  train.py                train, compare, save model and metrics
  explain.py  roadmap.py  report.py
  templates/  static/     pages, styles, scripts
  models/                 best_model.pkl, metrics.json (created by training)
  dataset/                put your students.csv here
  Test_Folder/            sample_batch.csv
  instance/               secret key (created on first run)
  database.db             users, predictions, audit log (created on first run)
```
