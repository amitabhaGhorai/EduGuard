"""Command-line account management for EduGuard.

    python manage.py list-users
    python manage.py create-user USERNAME --role faculty --name "Dr. Rao"
    python manage.py reset-password USERNAME
    python manage.py seed-demo        # adds faculty.demo and student.demo for trying the roles

Passwords are asked for on the keyboard (they are not echoed).
"""

import argparse
import getpass
import sys

import db as database
import security as sec

DEMO_PASSWORD = "Demo@1234"


def _ask_password(username):
    while True:
        pw = getpass.getpass("Password: ")
        err = sec.password_error(pw, username)
        if err:
            print(err)
            continue
        if pw != getpass.getpass("Repeat password: "):
            print("The two passwords don't match.")
            continue
        return pw


def _insert(conn, username, name, role, password, must_change):
    conn.execute(
        "INSERT INTO users (username, full_name, email, password_hash, role, active, must_change_password, "
        "created_at) VALUES (?,?,?,?,?,1,?,?)",
        (username, name, "", sec.hash_password(password), role, 1 if must_change else 0, database.now()))
    database.audit(conn, "user_created", f"{username} as {role} (command line)", username="manage.py")


def main():
    ap = argparse.ArgumentParser(description="EduGuard account management")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-users")
    c = sub.add_parser("create-user")
    c.add_argument("username")
    c.add_argument("--role", choices=sec.ROLES, default="faculty")
    c.add_argument("--name", default=None)
    r = sub.add_parser("reset-password")
    r.add_argument("username")
    sub.add_parser("seed-demo")
    args = ap.parse_args()

    database.init_db()
    sec.ensure_admin()
    conn = database.connect()
    with conn:
        if args.cmd == "list-users":
            for u in conn.execute("SELECT * FROM users ORDER BY role, username"):
                print(f"{u['username']:<20}{u['role']:<9}{'active' if u['active'] else 'disabled':<10}{u['full_name']}")
        elif args.cmd == "create-user":
            if not sec.USERNAME_RE.match(args.username):
                sys.exit("Username must be 3 to 30 characters: letters, numbers, dot, dash or underscore.")
            if conn.execute("SELECT 1 FROM users WHERE username = ?", (args.username,)).fetchone():
                sys.exit("That username already exists.")
            _insert(conn, args.username, args.name or args.username, args.role, _ask_password(args.username), False)
            print(f"Created {args.role} account '{args.username}'.")
        elif args.cmd == "reset-password":
            if not conn.execute("SELECT 1 FROM users WHERE username = ?", (args.username,)).fetchone():
                sys.exit("No such user.")
            conn.execute("UPDATE users SET password_hash = ?, must_change_password = 0, active = 1 "
                         "WHERE username = ?", (sec.hash_password(_ask_password(args.username)), args.username))
            database.audit(conn, "password_reset", f"{args.username} (command line)", username="manage.py")
            print("Password updated.")
        elif args.cmd == "seed-demo":
            for username, name, role in (("faculty.demo", "Dr. Meera Rao", "faculty"),
                                         ("student.demo", "Arjun Nair", "student")):
                if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                    print(f"{username} already exists.")
                else:
                    _insert(conn, username, name, role, DEMO_PASSWORD, False)
                    print(f"Created {role} '{username}' with password {DEMO_PASSWORD}")
    conn.close()


if __name__ == "__main__":
    main()
