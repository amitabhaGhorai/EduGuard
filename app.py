"""EduGuard - Flask web application for student performance prediction.

    python train.py --demo     # or: python train.py   (your own students.csv)
    python app.py              # then open http://127.0.0.1:5000

First run: sign in as  admin / Admin@123  (you are asked to change the password straight away).

Roles
-----
student  - predicts for themselves, sees only their own results
faculty  - predicts, batch (CSV) predictions, sees every prediction, analytics, model page
admin    - everything above plus user management, audit log and model retraining
"""

import csv
import io
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import uuid
from collections import Counter
from datetime import datetime, timedelta

import joblib
import pandas as pd
from flask import (Flask, Response, abort, flash, g, jsonify, redirect, render_template,
                   request, session, url_for)

import db as database
import security as sec
from config import (APP_VERSION, DATASET_DIR, FEATURES, GROUP_INFO, INPUT_FEATURES, INSTANCE_DIR, METRICS_PATH,
                    MODEL_PATH, MODELS_DIR, ROOT, SUCCESS_CLASSES, TRAIN_LOG_PATH, parse_inputs,
                    prepare, risk_level, validate_frame)
from explain import class_names, explain_prediction
from report import build_pdf
from roadmap import build_roadmap
from ui import icon, initials, logo, nicedate

MAX_BATCH_ROWS = 5000
PAGE_SIZE = 20
OPEN_REGISTRATION = os.environ.get("EDUGUARD_OPEN_REGISTRATION", "1") != "0"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def get_secret_key():
    env = os.environ.get("EDUGUARD_SECRET")
    if env:
        return env
    INSTANCE_DIR.mkdir(exist_ok=True)
    path = INSTANCE_DIR / "secret.key"
    if path.exists():
        return path.read_text().strip()
    key = secrets.token_hex(32)
    path.write_text(key)
    return key


app = Flask(__name__, template_folder=".")
app.config.update(
    SECRET_KEY=get_secret_key(),
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)
app.jinja_env.globals.update(icon=icon, logo=logo, csrf_token=sec.csrf_token, version=APP_VERSION)
app.jinja_env.filters.update(nicedate=nicedate, initials=initials)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
BUNDLE = None


def load_bundle():
    global BUNDLE
    BUNDLE = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def load_metrics():
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text())
        except ValueError:
            return None
    return None


def predict_named(X):
    """List of {class name: probability} dicts, one per row."""
    names = class_names(BUNDLE)
    return [{n: float(p) for n, p in zip(names, row)} for row in BUNDLE["model"].predict_proba(X)]


def success_of(probs):
    return sum(probs.get(c, 0.0) for c in SUCCESS_CLASSES)


def compute_detail(inputs, predicted):
    """Explanation and 14-day roadmap for one student."""
    X = prepare(pd.DataFrame([inputs]))
    exp = explain_prediction(BUNDLE, X)
    issues, roadmap = build_roadmap(X.iloc[0].to_dict(), exp["factors"], predicted, BUNDLE["medians"])
    return {"method": exp["method"], "factors": exp["factors"], "issues": issues, "roadmap": roadmap}


# ----------------------------------------------------------------------------
# Database helpers
# ----------------------------------------------------------------------------
def get_db():
    if "db" not in g:
        g.db = database.connect()
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def scalar(sql, params=()):
    return get_db().execute(sql, params).fetchone()[0]


def log(action, detail="", user=None, username=None):
    conn = get_db()
    with conn:
        database.audit(conn, action, detail, user or g.get("user"), request.remote_addr, username)


def save_prediction(conn, user, label, batch_id, inputs, predicted, probs, detail=None):
    success = success_of(probs)
    cur = conn.execute(
        "INSERT INTO predictions (created_at, user_id, role, student_label, batch_id, inputs_json, "
        "predicted, probabilities_json, success, risk, model_name, model_trained_at, detail_json) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (database.now(), user["id"], user["role"], label, batch_id, json.dumps(inputs), predicted,
         json.dumps(probs), success, risk_level(success), BUNDLE["name"], BUNDLE["trained_at"],
         json.dumps(detail) if detail else None))
    return cur.lastrowid


def _fmt_input(f, v):
    if f["kind"] == "category":
        return dict(f["choices"]).get(str(v), str(v))
    if f["kind"] == "choice":
        return dict(f["choices"]).get(int(v), str(v))
    text = f"{v:,.1f}".rstrip("0").rstrip(".") if f["kind"] == "float" else f"{int(v):,}"
    unit = f["unit"]
    if unit.endswith("s") and text == "1":
        unit = unit[:-1]
    return f"{text} {unit}".strip()


def display_inputs(inputs):
    """Flat [(label, text)] list, used by the PDF report."""
    return [(f["label"], _fmt_input(f, inputs[f["name"]])) for f in FEATURES]


def grouped_inputs(inputs):
    """Same data grouped by section for the result page."""
    groups = []
    for f in FEATURES:
        if not groups or groups[-1]["name"] != f["group"]:
            groups.append({"name": f["group"], "icon": GROUP_INFO[f["group"]]["icon"], "rows": []})
        groups[-1]["rows"].append((f["label"], _fmt_input(f, inputs[f["name"]]), f["source"]))
    return groups


def glance_tiles(inputs):
    """Key figures in plain words for the top of the result page."""
    due, sub, late = inputs["assignments_due"], inputs["assignments_submitted"], inputs["assignments_late"]
    return [
        {"label": "Class attendance", "value": f"{inputs['attendance_rate']:g}%", "note": "of classes attended"},
        {"label": "Self-study", "value": f"{inputs['study_hours_per_week']:g} h", "note": "per week outside class"},
        {"label": "Assignments handed in", "value": f"{sub} of {due}",
         "note": f"{late} handed in late" if sub else "nothing handed in yet"},
        {"label": "Average marks", "value": f"{(inputs['avg_assignment_marks'] + inputs['avg_test_marks']) / 2:.0f}%",
         "note": "assignments and tests combined"},
    ]


def csv_safe(value):
    """Stop spreadsheet programs from running a cell that starts with = + - or @."""
    s = str(value)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


def paginate(total, page):
    pages = max(1, math.ceil(total / PAGE_SIZE))
    return min(max(page, 1), pages), pages


def is_staff():
    return g.user is not None and g.user["role"] in sec.STAFF


# ----------------------------------------------------------------------------
# Request lifecycle
# ----------------------------------------------------------------------------
@app.before_request
def load_user_and_guard():
    g.user = None
    uid = session.get("uid")
    if uid:
        row = get_db().execute("SELECT * FROM users WHERE id = ? AND active = 1", (uid,)).fetchone()
        if row:
            g.user = dict(row)
        else:
            session.clear()
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and not sec.csrf_ok():
        abort(400)
    if (g.user and g.user["must_change_password"]
            and request.endpoint not in ("profile", "change_password", "logout", "static")):
        flash("Choose a new password before you continue.", "warning")
        return redirect(url_for("profile"))


@app.after_request
def add_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    if request.endpoint != "static":
        resp.headers["Cache-Control"] = "no-store"
    return resp


def build_nav(user):
    if not user:
        return []
    staff = user["role"] in sec.STAFF
    work = [
        {"label": "Dashboard", "endpoint": "dashboard", "icon": "grid", "match": ("dashboard",)},
        {"label": "New prediction", "endpoint": "predict", "icon": "activity", "match": ("predict", "result")},
    ]
    if staff:
        work.append({"label": "Batch prediction", "endpoint": "batch", "icon": "upload",
                     "match": ("batch", "batch_download")})
    work.append({"label": "History" if staff else "My predictions", "endpoint": "history",
                 "icon": "clock", "match": ("history",)})
    sections = [{"title": "Workspace", "items": work}]
    if staff:
        sections.append({"title": "Insights", "items": [
            {"label": "Analytics", "endpoint": "analytics", "icon": "bars", "match": ("analytics",)},
            {"label": "Model", "endpoint": "model", "icon": "cpu", "match": ("model",)},
        ]})
    if user["role"] == "admin":
        sections.append({"title": "Administration", "items": [
            {"label": "Users", "endpoint": "admin_users", "icon": "users", "match": ("admin_users",)},
            {"label": "Audit log", "endpoint": "admin_audit", "icon": "shield", "match": ("admin_audit",)},
        ]})
    return sections


@app.context_processor
def inject_globals():
    return {
        "user": g.get("user"), "nav": build_nav(g.get("user")),
        "model_ready": BUNDLE is not None,
        "demo_model": bool(BUNDLE and BUNDLE.get("trained_on") == "demo"),
        "model_name": BUNDLE["name"] if BUNDLE else None,
        "open_registration": OPEN_REGISTRATION,
    }


ERRORS = {
    400: ("Request not accepted", "The form expired or was invalid. Go back, refresh the page and try again."),
    403: ("You don't have access", "Your role doesn't include this page. Ask an administrator if you need it."),
    404: ("Page not found", "The page or record you asked for doesn't exist, or it belongs to someone else."),
    413: ("File too large", "Uploads are limited to 10 MB. Split the file and try again."),
    500: ("Something went wrong", "The error has been logged. Try again, and tell an administrator if it keeps happening."),
}


def render_error(code):
    title, text = ERRORS.get(code, ("Error", "Something went wrong."))
    return render_template("error.html", code=code, title=title, text=text), code


for _code in ERRORS:
    app.register_error_handler(_code, lambda e, c=_code: render_error(c))


# ----------------------------------------------------------------------------
# Sign in, register, sign out
# ----------------------------------------------------------------------------
@app.route("/")
def home():
    return redirect(url_for("dashboard" if g.user else "login"))


@app.route("/health")
def health():
    return jsonify(status="ok", model_ready=BUNDLE is not None)


@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("dashboard"))
    nxt = sec.safe_next(request.values.get("next"))
    username = ""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        ip = request.remote_addr or ""
        conn = get_db()
        if not username or not password:
            flash("Enter your username and password.", "error")
        elif sec.is_locked(conn, username, ip):
            log("login_blocked", "Too many failed attempts", username=username)
            flash(f"Too many failed attempts. Wait {sec.LOCK_MINUTES} minutes, then try again.", "error")
        else:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if row is None:
                sec.burn_time()
            ok = row is not None and sec.verify_password(row["password_hash"], password)
            if ok and not row["active"]:
                log("login_failed", "Account disabled", username=username)
                flash("This account is disabled. Ask an administrator to turn it back on.", "error")
            elif ok:
                session.clear()
                session["uid"] = row["id"]
                session.permanent = True
                with conn:
                    sec.record_attempt(conn, username, ip, True)
                    conn.execute("UPDATE users SET last_login = ? WHERE id = ?", (database.now(), row["id"]))
                    database.audit(conn, "login", "Signed in", dict(row), ip)
                return redirect(nxt or url_for("dashboard"))
            else:
                with conn:
                    sec.record_attempt(conn, username, ip, False)
                log("login_failed", "Wrong username or password", username=username)
                flash("That username and password don't match.", "error")
    return render_template("login.html", username=username, next=nxt,
                           show_default_hint=sec.default_admin_untouched())


@app.route("/register", methods=["GET", "POST"])
def register():
    if g.user:
        return redirect(url_for("dashboard"))
    if not OPEN_REGISTRATION:
        abort(404)
    form = {}
    if request.method == "POST":
        form = {k: request.form.get(k, "").strip() for k in ("full_name", "username", "email")}
        password, confirm = request.form.get("password", ""), request.form.get("confirm", "")
        errors = []
        if not 2 <= len(form["full_name"]) <= 60:
            errors.append("Enter your full name (2 to 60 characters).")
        if not sec.USERNAME_RE.match(form["username"]):
            errors.append("Username must be 3 to 30 characters: letters, numbers, dot, dash or underscore.")
        elif scalar("SELECT COUNT(*) FROM users WHERE username = ?", (form["username"],)):
            errors.append("That username is taken. Try another one.")
        if form["email"] and not EMAIL_RE.match(form["email"]):
            errors.append("That email address doesn't look right.")
        pw_err = sec.password_error(password, form["username"])
        if pw_err:
            errors.append(pw_err)
        elif password != confirm:
            errors.append("The two passwords don't match.")
        if errors:
            for e in errors:
                flash(e, "error")
        else:
            conn = get_db()
            with conn:
                conn.execute(
                    "INSERT INTO users (username, full_name, email, password_hash, role, active, "
                    "must_change_password, created_at) VALUES (?,?,?,?,?,1,0,?)",
                    (form["username"], form["full_name"], form["email"],
                     sec.hash_password(password), "student", database.now()))
                database.audit(conn, "register", "New student account", None, request.remote_addr,
                               form["username"])
            flash("Account created. Sign in to continue.", "success")
            return redirect(url_for("login"))
    return render_template("register.html", form=form)


@app.route("/logout", methods=["POST"])
@sec.login_required
def logout():
    log("logout", "Signed out")
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))


# ----------------------------------------------------------------------------
# Profile
# ----------------------------------------------------------------------------
@app.route("/profile")
@sec.login_required
def profile():
    n = scalar("SELECT COUNT(*) FROM predictions WHERE user_id = ?", (g.user["id"],))
    return render_template("profile.html", n_predictions=n)


@app.route("/profile/update", methods=["POST"])
@sec.login_required
def profile_update():
    name = request.form.get("full_name", "").strip()
    email = request.form.get("email", "").strip()
    if not 2 <= len(name) <= 60:
        flash("Enter your full name (2 to 60 characters).", "error")
    elif email and not EMAIL_RE.match(email):
        flash("That email address doesn't look right.", "error")
    else:
        conn = get_db()
        with conn:
            conn.execute("UPDATE users SET full_name = ?, email = ? WHERE id = ?", (name, email, g.user["id"]))
        log("profile_updated", "Name or email changed")
        flash("Profile saved.", "success")
    return redirect(url_for("profile"))


@app.route("/profile/password", methods=["POST"])
@sec.login_required
def change_password():
    current = request.form.get("current", "")
    new, confirm = request.form.get("new", ""), request.form.get("confirm", "")
    if not sec.verify_password(g.user["password_hash"], current):
        flash("Your current password is not correct.", "error")
    elif sec.password_error(new, g.user["username"]):
        flash(sec.password_error(new, g.user["username"]), "error")
    elif new != confirm:
        flash("The two new passwords don't match.", "error")
    elif sec.verify_password(g.user["password_hash"], new):
        flash("Choose a password you haven't used for this account.", "error")
    else:
        conn = get_db()
        with conn:
            conn.execute("UPDATE users SET password_hash = ?, must_change_password = 0 WHERE id = ?",
                         (sec.hash_password(new), g.user["id"]))
        log("password_changed", "Password changed")
        flash("Password changed.", "success")
    return redirect(url_for("profile"))


# ----------------------------------------------------------------------------
# Dashboard
# ----------------------------------------------------------------------------
@app.route("/dashboard")
@sec.login_required
def dashboard():
    conn = get_db()
    if g.user["role"] == "student":
        mine = conn.execute(
            "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT 5", (g.user["id"],)).fetchall()
        total = scalar("SELECT COUNT(*) FROM predictions WHERE user_id = ?", (g.user["id"],))
        return render_template("dashboard_student.html", mine=mine, total=total)

    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    risk_rows = {r["risk"]: r["n"] for r in conn.execute(
        "SELECT risk, COUNT(*) AS n FROM predictions GROUP BY risk")}
    outcome_rows = {r["predicted"]: r["n"] for r in conn.execute(
        "SELECT predicted, COUNT(*) AS n FROM predictions GROUP BY predicted")}
    since = (datetime.now() - timedelta(days=13)).strftime("%Y-%m-%d 00:00:00")
    per_day = {r["d"]: r["n"] for r in conn.execute(
        "SELECT substr(created_at, 1, 10) AS d, COUNT(*) AS n FROM predictions "
        "WHERE created_at >= ? GROUP BY d", (since,))}
    days = []
    for i in range(13, -1, -1):
        d = datetime.now() - timedelta(days=i)
        days.append({"date": d.strftime("%Y-%m-%d"), "label": d.strftime("%d %b"),
                     "n": per_day.get(d.strftime("%Y-%m-%d"), 0)})
    top = max([d["n"] for d in days] + [1])
    for d in days:
        d["pct"] = max(6, round(d["n"] / top * 100)) if d["n"] else 0
    data = {
        "total": scalar("SELECT COUNT(*) FROM predictions"),
        "week": scalar("SELECT COUNT(*) FROM predictions WHERE created_at >= ?", (week_ago,)),
        "users": scalar("SELECT COUNT(*) FROM users WHERE active = 1"),
        "avg_success": scalar("SELECT AVG(success) FROM predictions") or 0,
        "risk": {k: risk_rows.get(k, 0) for k in ("High", "Medium", "Low")},
        "outcomes": [{"label": k, "value": outcome_rows.get(k, 0)}
                     for k in ("Distinction", "Pass", "Fail", "Withdrawn")],
        "days": days,
        "attention": conn.execute(
            "SELECT id, student_label, success, created_at, predicted FROM predictions "
            "WHERE risk = 'High' ORDER BY id DESC LIMIT 6").fetchall(),
        "recent": conn.execute(
            "SELECT p.id, p.student_label, p.predicted, p.risk, p.success, p.created_at, u.full_name AS requester "
            "FROM predictions p LEFT JOIN users u ON u.id = p.user_id ORDER BY p.id DESC LIMIT 8").fetchall(),
    }
    return render_template("dashboard.html", d=data, metrics=load_metrics())


# ----------------------------------------------------------------------------
# Predict
# ----------------------------------------------------------------------------
def _example_profiles():
    typical = {f["name"]: f["default"] for f in FEATURES}
    at_risk = dict(typical, attendance_rate=48, study_hours_per_week=3, online_logins_per_week=1, paid_work_hours=25,
                   assignments_due=6, assignments_submitted=2, assignments_late=2, avg_assignment_marks=42,
                   avg_test_marks=38, failed_subjects_before=2, entry_qualification=0, age_band=2)
    strong = dict(typical, attendance_rate=96, study_hours_per_week=16, online_logins_per_week=12, paid_work_hours=0,
                  assignments_due=6, assignments_submitted=6, assignments_late=0, avg_assignment_marks=84,
                  avg_test_marks=80, failed_subjects_before=0, entry_qualification=2, age_band=1)
    return [("Typical student", typical), ("At-risk example", at_risk), ("Strong student", strong)]


@app.route("/predict", methods=["GET", "POST"])
@sec.login_required
def predict():
    groups = {}
    for f in FEATURES:
        groups.setdefault(f["group"], []).append(f)
    if request.method == "POST":
        if BUNDLE is None:
            flash("No trained model yet. An administrator needs to train one first.", "error")
            return redirect(url_for("dashboard"))
        values, errors = parse_inputs(request.form)
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("predict.html", groups=groups, form=request.form,
                                   examples=_example_profiles(), group_info=GROUP_INFO)
        if g.user["role"] == "student":
            label = g.user["full_name"]
        else:
            label = (request.form.get("student_label") or "").strip()[:60] or "Unnamed student"
        probs = predict_named(prepare(pd.DataFrame([values])))[0]
        predicted = max(probs, key=probs.get)
        detail = compute_detail(values, predicted)
        conn = get_db()
        with conn:
            pid = save_prediction(conn, g.user, label, None, values, predicted, probs, detail)
        log("predict", f"#{pid} {label}: {predicted}")
        return redirect(url_for("result", pid=pid))
    return render_template("predict.html", groups=groups, form={}, examples=_example_profiles(),
                           group_info=GROUP_INFO)


def get_record(pid):
    row = get_db().execute(
        "SELECT p.*, u.full_name AS requester FROM predictions p "
        "LEFT JOIN users u ON u.id = p.user_id WHERE p.id = ?", (pid,)).fetchone()
    if row is None or (g.user["role"] == "student" and row["user_id"] != g.user["id"]):
        abort(404)
    return row


class OldRecord(Exception):
    """A saved prediction made with an earlier set of input fields."""


def build_view(rec):
    inputs = json.loads(rec["inputs_json"])
    if any(f["name"] not in inputs for f in FEATURES):
        raise OldRecord()
    probs = json.loads(rec["probabilities_json"])
    detail = json.loads(rec["detail_json"]) if rec["detail_json"] else None
    stale = False
    if detail is None:   # batch rows: explain on first open
        detail = compute_detail(inputs, rec["predicted"])
        conn = get_db()
        with conn:
            conn.execute("UPDATE predictions SET detail_json = ? WHERE id = ?", (json.dumps(detail), rec["id"]))
        stale = rec["model_trained_at"] != BUNDLE["trained_at"]
    who = rec["requester"] or "Unknown user"
    return {
        "id": rec["id"], "label": rec["student_label"], "created_at": rec["created_at"],
        "requested_by": f"{who} ({rec['role']})" if rec["role"] else who,
        "predicted": rec["predicted"], "probs": sorted(probs.items(), key=lambda kv: -kv[1]),
        "success_pct": (rec["success"] or 0) * 100, "risk": rec["risk"],
        "method": detail["method"], "factors": detail["factors"], "issues": detail["issues"],
        "roadmap": detail["roadmap"], "inputs": display_inputs(inputs),
        "input_groups": grouped_inputs(inputs), "glance": glance_tiles(inputs),
        "trained_on": BUNDLE.get("trained_on"), "model_name": rec["model_name"],
        "batch": rec["batch_id"], "stale": stale,
    }


@app.route("/result/<int:pid>")
@sec.login_required
def result(pid):
    rec = get_record(pid)
    if BUNDLE is None:
        flash("The trained model is missing, so this result can't be shown. Train a model first.", "error")
        return redirect(url_for("dashboard"))
    try:
        view = build_view(rec)
    except OldRecord:
        flash("That prediction was recorded with an older version of the form, so it can't be reopened.", "warning")
        return redirect(url_for("history"))
    return render_template("result.html", v=view)


@app.route("/report/<int:pid>.pdf")
@sec.login_required
def report(pid):
    rec = get_record(pid)
    if BUNDLE is None:
        abort(404)
    try:
        pdf = build_pdf(build_view(rec))
    except OldRecord:
        abort(404)
    log("report_download", f"#{pid}")
    return Response(pdf, mimetype="application/pdf",
                    headers={"Content-Disposition": f"inline; filename=eduguard_report_{pid}.pdf"})


# ----------------------------------------------------------------------------
# Batch (faculty and admin)
# ----------------------------------------------------------------------------
@app.route("/batch", methods=["GET", "POST"])
@sec.roles_required(*sec.STAFF)
def batch():
    if request.method == "GET":
        return render_template("batch.html", summary=None, columns=INPUT_FEATURES)
    if BUNDLE is None:
        flash("No trained model yet. An administrator needs to train one first.", "error")
        return redirect(url_for("batch"))
    file = request.files.get("file")
    if not file or not file.filename.lower().endswith(".csv"):
        flash("Choose a .csv file to upload.", "error")
        return redirect(url_for("batch"))
    try:
        raw = pd.read_csv(file)
    except Exception as exc:
        flash(f"That file couldn't be read as a CSV: {exc}", "error")
        return redirect(url_for("batch"))
    if raw.empty or len(raw) > MAX_BATCH_ROWS:
        flash(f"The file needs between 1 and {MAX_BATCH_ROWS:,} rows.", "error")
        return redirect(url_for("batch"))
    clean, errors = validate_frame(raw)
    if errors:
        for e in errors:
            flash(e, "error")
        return redirect(url_for("batch"))

    probs = predict_named(prepare(clean))
    id_col = next((c for c in ("student_id", "id_student", "name") if c in raw.columns), None)
    batch_id = uuid.uuid4().hex[:10]
    records = clean[INPUT_FEATURES].to_dict(orient="records")
    rows = []
    conn = get_db()
    with conn:
        for i, (inp, p) in enumerate(zip(records, probs)):
            label = (str(raw[id_col].iloc[i]) if id_col else f"row {i + 1}")[:60]
            pred = max(p, key=p.get)
            pid = save_prediction(conn, g.user, label, batch_id, inp, pred, p)
            s = success_of(p)
            rows.append({"id": pid, "label": label, "predicted": pred, "success": s * 100, "risk": risk_level(s)})
    log("batch_predict", f"{len(rows)} students, batch {batch_id}")
    rows.sort(key=lambda r: r["success"])           # most at-risk first
    summary = {"n": len(rows), "counts": dict(Counter(r["predicted"] for r in rows)),
               "risks": dict(Counter(r["risk"] for r in rows)), "batch_id": batch_id,
               "rows": rows[:100]}
    return render_template("batch.html", summary=summary, columns=INPUT_FEATURES)


@app.route("/batch/template.csv")
@sec.roles_required(*sec.STAFF)
def batch_template():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["student_id"] + INPUT_FEATURES)
    for i, (_, vals) in enumerate(_example_profiles(), start=1):
        w.writerow([f"S{i:03d}"] + [vals[n] for n in INPUT_FEATURES])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=eduguard_batch_template.csv"})


@app.route("/batch/<batch_id>/download")
@sec.roles_required(*sec.STAFF)
def batch_download(batch_id):
    rows = get_db().execute("SELECT * FROM predictions WHERE batch_id = ? ORDER BY id", (batch_id,)).fetchall()
    if not rows:
        abort(404)
    out = []
    for r in rows:
        probs = json.loads(r["probabilities_json"])
        rec = {"student": csv_safe(r["student_label"]), **json.loads(r["inputs_json"]),
               "predicted_outcome": r["predicted"], "risk_level": r["risk"],
               "chance_of_success": round(r["success"] or 0, 3)}
        rec.update({f"prob_{k}": round(v, 3) for k, v in probs.items()})
        out.append(rec)
    buf = io.StringIO()
    pd.DataFrame(out).to_csv(buf, index=False)
    log("batch_download", batch_id)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=eduguard_batch_{batch_id}.csv"})


# ----------------------------------------------------------------------------
# History
# ----------------------------------------------------------------------------
def history_filters():
    args = {k: request.args.get(k, "").strip() for k in ("q", "risk", "outcome", "scope")}
    where, params = [], []
    if g.user["role"] == "student" or args["scope"] == "mine":
        where.append("p.user_id = ?")
        params.append(g.user["id"])
    if args["q"]:
        where.append("p.student_label LIKE ?")
        params.append(f"%{args['q']}%")
    if args["risk"] in ("High", "Medium", "Low"):
        where.append("p.risk = ?")
        params.append(args["risk"])
    if args["outcome"] in ("Distinction", "Pass", "Fail", "Withdrawn"):
        where.append("p.predicted = ?")
        params.append(args["outcome"])
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    return {k: v for k, v in args.items() if v}, clause, params


@app.route("/history")
@sec.login_required
def history():
    args, clause, params = history_filters()
    total = scalar(f"SELECT COUNT(*) FROM predictions p{clause}", params)
    page, pages = paginate(total, request.args.get("page", 1, type=int))
    rows = get_db().execute(
        "SELECT p.id, p.created_at, p.student_label, p.batch_id, p.predicted, p.risk, p.success, "
        f"u.full_name AS requester FROM predictions p LEFT JOIN users u ON u.id = p.user_id{clause} "
        "ORDER BY p.id DESC LIMIT ? OFFSET ?", params + [PAGE_SIZE, (page - 1) * PAGE_SIZE]).fetchall()
    return render_template("history.html", rows=rows, args=args, page=page, pages=pages, total=total)


@app.route("/history/export.csv")
@sec.roles_required(*sec.STAFF)
def history_export():
    args, clause, params = history_filters()
    rows = get_db().execute(
        "SELECT p.id, p.created_at, p.student_label, p.predicted, p.risk, p.success, p.batch_id, "
        f"u.full_name AS requester, u.role AS role FROM predictions p LEFT JOIN users u ON u.id = p.user_id{clause} "
        "ORDER BY p.id DESC LIMIT 20000", params).fetchall()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "when", "student", "predicted", "risk", "chance_of_success", "requested_by", "role", "batch"])
    for r in rows:
        w.writerow([r["id"], r["created_at"], csv_safe(r["student_label"]), r["predicted"], r["risk"],
                    round(r["success"] or 0, 3), csv_safe(r["requester"] or ""), r["role"] or "", r["batch_id"] or ""])
    log("history_export", f"{len(rows)} rows")
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=eduguard_history.csv"})


# ----------------------------------------------------------------------------
# Analytics and model (faculty and admin)
# ----------------------------------------------------------------------------
def _items(d, order=None):
    keys = order or list(d)
    return [{"label": k, "value": d[k]} for k in keys if k in d]


@app.route("/analytics")
@sec.roles_required(*sec.STAFF)
def analytics():
    metrics = load_metrics()
    ins = (metrics or {}).get("insights") or {}
    made = {r["predicted"]: r["n"] for r in get_db().execute(
        "SELECT predicted, COUNT(*) AS n FROM predictions GROUP BY predicted")}
    return render_template(
        "analytics.html", metrics=metrics,
        outcomes=_items(ins.get("outcomes", {}), ["Distinction", "Pass", "Fail", "Withdrawn"]),
        subjects=_items(ins.get("subjects", {})), education=_items(ins.get("education", {})),
        made=_items(made, ["Distinction", "Pass", "Fail", "Withdrawn"]),
        made_total=sum(made.values()))


def _log_tail(lines=25):
    if not TRAIN_LOG_PATH.exists():
        return ""
    text = TRAIN_LOG_PATH.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.strip().splitlines()[-lines:])


@app.route("/model")
@sec.roles_required(*sec.STAFF)
def model():
    metrics = load_metrics()
    return render_template("model.html", metrics=metrics, train=dict(TRAIN), log_tail=_log_tail(),
                           csv_ready=(DATASET_DIR / "students.csv").exists(),
                           bundle=BUNDLE)


TRAIN = {"running": False, "ok": None, "mode": None, "started": None, "finished": None, "message": ""}
TRAIN_LOCK = threading.Lock()


def _train_worker(mode, actor):
    cmd = [sys.executable, "train.py", "--rebuild"] + (["--demo"] if mode == "demo" else [])
    ok, message = False, ""
    try:
        MODELS_DIR.mkdir(exist_ok=True)
        with open(TRAIN_LOG_PATH, "w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=3 * 3600)
        ok = proc.returncode == 0
        message = "Training finished. The new model is live." if ok else "Training stopped with an error. See the log."
    except Exception as exc:
        message = f"Training could not start: {exc}"
    if ok:
        load_bundle()
    TRAIN.update(running=False, ok=ok, finished=database.now(), message=message)
    conn = database.connect()
    try:
        with conn:
            database.audit(conn, "model_retrain_done" if ok else "model_retrain_failed", message, username=actor)
    finally:
        conn.close()


@app.route("/admin/retrain", methods=["POST"])
@sec.roles_required("admin")
def retrain():
    mode = request.form.get("mode")
    if mode not in ("demo", "csv"):
        abort(400)
    if mode == "csv" and not (DATASET_DIR / "students.csv").exists():
        flash("students.csv is not in the dataset folder yet. Copy your file there, then try again.", "error")
        return redirect(url_for("model"))
    with TRAIN_LOCK:
        if TRAIN["running"]:
            flash("Training is already running.", "warning")
            return redirect(url_for("model"))
        TRAIN.update(running=True, ok=None, mode=mode, started=database.now(), finished=None,
                     message="Training started.")
        threading.Thread(target=_train_worker, args=(mode, g.user["username"]), daemon=True).start()
    log("model_retrain_start", f"Data: {mode}")
    flash("Training started. This page updates when it finishes.", "info")
    return redirect(url_for("model"))


@app.route("/admin/retrain/status")
@sec.roles_required("admin")
def retrain_status():
    return jsonify(dict(TRAIN, log=_log_tail()))


# ----------------------------------------------------------------------------
# Administration
# ----------------------------------------------------------------------------
@app.route("/admin/users")
@sec.roles_required("admin")
def admin_users():
    users = get_db().execute(
        "SELECT u.*, (SELECT COUNT(*) FROM predictions p WHERE p.user_id = u.id) AS n_pred "
        "FROM users u ORDER BY u.role, u.username").fetchall()
    return render_template("admin_users.html", users=users, roles=sec.ROLES)


@app.route("/admin/users/create", methods=["POST"])
@sec.roles_required("admin")
def admin_user_create():
    username = request.form.get("username", "").strip()
    name = request.form.get("full_name", "").strip()
    email = request.form.get("email", "").strip()
    role = request.form.get("role", "student")
    password = request.form.get("password", "")
    errors = []
    if role not in sec.ROLES:
        errors.append("Pick a role from the list.")
    if not 2 <= len(name) <= 60:
        errors.append("Enter the person's full name.")
    if not sec.USERNAME_RE.match(username):
        errors.append("Username must be 3 to 30 characters: letters, numbers, dot, dash or underscore.")
    elif scalar("SELECT COUNT(*) FROM users WHERE username = ?", (username,)):
        errors.append("That username is taken.")
    if email and not EMAIL_RE.match(email):
        errors.append("That email address doesn't look right.")
    generated = not password
    if generated:
        password = sec.temporary_password()
    elif sec.password_error(password, username):
        errors.append(sec.password_error(password, username))
    if errors:
        for e in errors:
            flash(e, "error")
        return redirect(url_for("admin_users"))
    conn = get_db()
    with conn:
        conn.execute(
            "INSERT INTO users (username, full_name, email, password_hash, role, active, "
            "must_change_password, created_at) VALUES (?,?,?,?,?,1,1,?)",
            (username, name, email, sec.hash_password(password), role, database.now()))
    log("user_created", f"{username} as {role}")
    flash(f"Account created for {name}. Temporary password: {password}. It is shown once; "
          "they must change it at first sign-in." if generated else
          f"Account created for {name}. They must change the password at first sign-in.", "success")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/<int:uid>/update", methods=["POST"])
@sec.roles_required("admin")
def admin_user_update(uid):
    target = get_db().execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    if target is None:
        abort(404)
    if uid == g.user["id"]:
        flash("You can't change your own role or turn off your own account.", "error")
        return redirect(url_for("admin_users"))
    role = request.form.get("role", target["role"])
    active = 1 if request.form.get("active") == "1" else 0
    if role not in sec.ROLES:
        abort(400)
    conn = get_db()
    with conn:
        conn.execute("UPDATE users SET role = ?, active = ? WHERE id = ?", (role, active, uid))
    changes = []
    if role != target["role"]:
        changes.append(f"role {target['role']} to {role}")
    if active != target["active"]:
        changes.append("enabled" if active else "disabled")
    if changes:
        log("user_updated", f"{target['username']}: " + ", ".join(changes))
    flash(f"Saved changes for {target['full_name']}." if changes else "Nothing to change.", "success" if changes else "info")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/<int:uid>/reset", methods=["POST"])
@sec.roles_required("admin")
def admin_user_reset(uid):
    target = get_db().execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    if target is None:
        abort(404)
    temp = sec.temporary_password()
    conn = get_db()
    with conn:
        conn.execute("UPDATE users SET password_hash = ?, must_change_password = 1 WHERE id = ?",
                     (sec.hash_password(temp), uid))
    log("password_reset", target["username"])
    flash(f"New temporary password for {target['full_name']}: {temp}. It is shown once; "
          "they must change it at next sign-in.", "success")
    return redirect(url_for("admin_users"))


@app.route("/admin/audit")
@sec.roles_required("admin")
def admin_audit():
    q = request.args.get("q", "").strip()
    action = request.args.get("action", "").strip()
    where, params = [], []
    if q:
        where.append("(username LIKE ? OR detail LIKE ?)")
        params += [f"%{q}%", f"%{q}%"]
    if action:
        where.append("action = ?")
        params.append(action)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    total = scalar(f"SELECT COUNT(*) FROM audit_log{clause}", params)
    page, pages = paginate(total, request.args.get("page", 1, type=int))
    rows = get_db().execute(
        f"SELECT * FROM audit_log{clause} ORDER BY id DESC LIMIT ? OFFSET ?",
        params + [PAGE_SIZE, (page - 1) * PAGE_SIZE]).fetchall()
    actions = [r[0] for r in get_db().execute("SELECT DISTINCT action FROM audit_log ORDER BY action")]
    args = {k: v for k, v in (("q", q), ("action", action)) if v}
    return render_template("admin_audit.html", rows=rows, args=args, page=page, pages=pages,
                           total=total, actions=actions)


# ----------------------------------------------------------------------------
# Start-up
# ----------------------------------------------------------------------------
database.init_db()
load_bundle()
if sec.ensure_admin():
    print("\n  First run: signed-in account created ->  username: admin   password: Admin@123"
          "\n  You will be asked to choose a new password at first sign-in.\n")

if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
