"""Build a personalised 14-day academic intervention roadmap.

The plan is rule-based: it looks at the student's indicators, orders the
problems by how much they hurt the prediction (from the explanation), and
turns each problem into concrete day-by-day tasks. Nothing here is generated
text from an external service, so it is fast, free and predictable.
"""

PHASES = [(1, 3, "Diagnose and plan"), (4, 10, "Build momentum"), (11, 14, "Consolidate and review")]

# issue -> (features that signal it, list of (day, task))
ISSUES = {
    "pending_work": (
        ["assignment_completion_rate", "assignments_submitted"],
        [(1, "List every pending assignment with its deadline and rank them by weight."),
         (2, "Draft the outline of the earliest pending assignment (45 min)."),
         (4, "Finish and hand in the earliest pending assignment."),
         (7, "Work on the second pending assignment for two focused sessions."),
         (10, "Hand in the second pending assignment or ask your teacher for an extension in writing."),
         (12, "Plan the remaining assignments backwards from their deadlines.")],
    ),
    "late_work": (
        ["late_submission_rate"],
        [(2, "Set your own deadline 48 hours before every official deadline."),
         (5, "Add reminders for the next three deadlines to your phone or calendar."),
         (9, "Hand in the next assignment at least one day early to rebuild the habit.")],
    ),
    "low_attendance": (
        ["attendance_rate"],
        [(1, "Check your timetable and mark every class you will attend this fortnight."),
         (3, "Sit near the front and ask one question in each class."),
         (8, "Catch up on notes from any class you missed by borrowing them from a classmate."),
         (12, "Review your attendance so far and aim to stay above 80%.")],
    ),
    "low_study_time": (
        ["study_hours_per_week", "online_logins_per_week"],
        [(2, "Block fixed study slots in your week, aiming for at least 10 hours in total."),
         (4, "Work through one full unit of course material and take notes."),
         (8, "Complete the practice questions for the units you have covered."),
         (13, "Review all notes from the fortnight in a single 45-minute session.")],
    ),
    "work_overload": (
        ["paid_work_hours"],
        [(3, "Talk to your employer or your tutor about fitting study around your work hours."),
         (9, "Find two fixed weekly study slots that do not clash with work.")],
    ),
    "low_marks": (
        ["avg_assignment_marks", "avg_test_marks", "overall_marks", "failed_subjects_before"],
        [(3, "Re-read the feedback on your lowest-scoring work and list three fixes."),
         (6, "Attend a teacher's office hour with specific questions prepared."),
         (9, "Redo one past question on your weakest topic under timed conditions."),
         (12, "Ask a teacher or classmate to check one answer against the marking criteria.")],
    ),
}

MAINTAIN = [
    (2, "Keep your current routine: note which habits are working."),
    (5, "Try one stretch task, for example an extra practice quiz."),
    (9, "Help a classmate on the forum: teaching is a strong revision method."),
]


def _issues(values, medians):
    found = []
    if values["assignments_due"] > 0 and values["assignment_completion_rate"] < 0.7:
        found.append("pending_work")
    if values["late_submission_rate"] > 0.25:
        found.append("late_work")
    if values["attendance_rate"] < 75:
        found.append("low_attendance")
    if values["study_hours_per_week"] < 6 or values["online_logins_per_week"] < 3:
        found.append("low_study_time")
    if values["paid_work_hours"] > 20:
        found.append("work_overload")
    if values["overall_marks"] < 50 or values["failed_subjects_before"] >= 2:
        found.append("low_marks")
    return found


def build_roadmap(values, factors, predicted, medians):
    """Return (issue_labels, days) where days is a list of 14 dicts."""
    hurt = {f["feature"]: abs(f["share"]) for f in factors if f["direction"] == "hurts"}
    found = _issues(values, medians)
    found.sort(key=lambda k: sum(hurt.get(f, 0.0) for f in ISSUES[k][0]), reverse=True)

    tasks = {d: [] for d in range(1, 15)}
    tasks[1].append("Read your EduGuard report and write down the two factors that matter most.")
    if predicted in ("Fail", "Withdrawn"):
        tasks[2].append("Book a short meeting with a teacher or study adviser this week.")
    for issue in found:
        for day, text in ISSUES[issue][1]:
            tasks[day].append(text)
    if not found:
        for day, text in MAINTAIN:
            tasks[day].append(text)
    tasks[7].append("Mid-point check: compare progress with your Day 1 notes and adjust the plan.")
    tasks[14].append("Update your numbers and run the EduGuard prediction again to see what changed.")

    days = []
    for d in range(1, 15):
        phase = next(name for lo, hi, name in PHASES if lo <= d <= hi)
        days.append({"day": d, "phase": phase,
                     "tasks": tasks[d] or ["Steady study session on the learning platform (30 min)."]})
    return found, days
