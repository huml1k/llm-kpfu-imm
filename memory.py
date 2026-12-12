import json
import sqlite3
import time
import uuid

from agent import token_bound

DAY = 86400
SCHEMA = """
PRAGMA foreign_keys=ON;
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, last_request REAL, pending TEXT, pending_until REAL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    touched REAL, summary TEXT DEFAULT '', active INTEGER DEFAULT 1
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON sessions(user_id) WHERE active=1;
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY, session TEXT REFERENCES sessions(id) ON DELETE CASCADE,
    question TEXT, answer TEXT
);
CREATE TABLE IF NOT EXISTS facts (
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE, name TEXT, value TEXT,
    expires REAL, PRIMARY KEY(user_id, name)
);
CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY, session TEXT REFERENCES sessions(id) ON DELETE CASCADE,
    chat_id INTEGER, message_id INTEGER, answer TEXT, vote INTEGER
);
"""


class Memory:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def cleanup(self):
        now = time.time()
        with self.db:
            self.db.execute("DELETE FROM sessions WHERE touched < ?", (now - 7 * DAY,))
            self.db.execute("DELETE FROM facts WHERE expires <= ?", (now,))
            self.db.execute("UPDATE users SET pending=NULL WHERE pending_until <= ?", (now,))
            self.db.execute("""DELETE FROM users WHERE pending IS NULL
                AND coalesce(last_request,0) < ?
                AND id NOT IN (SELECT user_id FROM sessions UNION SELECT user_id FROM facts)""",
                            (now - DAY,))

    def allow_request(self, user):
        now = time.time()
        with self.db:
            row = self.db.execute("SELECT last_request FROM users WHERE id=?", (user,)).fetchone()
            if row and row[0] and now - row[0] < 4:
                return False
            self.db.execute("""INSERT INTO users(id,last_request) VALUES (?,?)
                ON CONFLICT(id) DO UPDATE SET last_request=excluded.last_request""", (user, now))
        return True

    def session(self, user, new=False):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO users(id) VALUES (?)", (user,))
            row = self.db.execute("SELECT id FROM sessions WHERE user_id=? AND active=1",
                                  (user,)).fetchone()
            if row and not new:
                self.db.execute("UPDATE sessions SET touched=? WHERE id=?", (time.time(), row[0]))
                return row[0]
            self.db.execute("UPDATE sessions SET active=0 WHERE user_id=? AND active=1", (user,))
            sid = uuid.uuid4().hex
            self.db.execute("INSERT INTO sessions(id,user_id,touched) VALUES (?,?,?)",
                            (sid, user, time.time()))
        return sid

    def pending(self, user, action):
        token = uuid.uuid4().hex[:16]
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO users(id) VALUES (?)", (user,))
            self.db.execute("UPDATE users SET pending=?,pending_until=? WHERE id=?",
                            (json.dumps([token, action]), time.time() + 300, user))
        return token

    def confirm(self, user, token):
        with self.db:
            row = self.db.execute("SELECT pending,pending_until FROM users WHERE id=?",
                                  (user,)).fetchone()
            if not row or not row[0] or row[1] <= time.time():
                return None
            expected, action = json.loads(row[0])
            if expected != token:
                return None
            self.db.execute("UPDATE users SET pending=NULL WHERE id=?", (user,))
            if action == "delete":
                self.db.execute("DELETE FROM users WHERE id=?", (user,))
            else:
                self.db.executemany("INSERT OR REPLACE INTO facts VALUES (?,?,?,?)", [
                    (user, k, v, time.time() + 180 * DAY) for k, v in action.items()
                ])
        return action

    def profile(self, user):
        return dict(self.db.execute("SELECT name,value FROM facts WHERE user_id=? AND expires>?",
                                    (user, time.time())))

    def history(self, sid, summarize):
        summary, = self.db.execute("SELECT summary FROM sessions WHERE id=?", (sid,)).fetchone()
        rows = list(self.db.execute("SELECT id,question,answer FROM turns WHERE session=? ORDER BY id",
                                    (sid,)))
        messages = [{"role": role, "content": value}
                    for _, question, answer in rows
                    for role, value in (("user", question), ("assistant", answer))]
        if len(rows) > 2 and token_bound([summary, messages]) > 2000:
            summary = summarize(summary, messages[:-4])
            with self.db:
                self.db.execute("UPDATE sessions SET summary=? WHERE id=?", (summary, sid))
                self.db.execute("DELETE FROM turns WHERE session=? AND id<=?", (sid, rows[-3][0]))
            messages = messages[-4:]
        return summary, messages

    def save(self, sid, question, answer):
        # Keep the verbatim turns in SQLite; limit their size only when prompting.
        with self.db:
            self.db.execute("INSERT INTO turns(session,question,answer) VALUES (?,?,?)",
                            (sid, question, answer))

    def register_feedback(self, token, sid, chat, message, answer):
        with self.db:
            self.db.execute("INSERT INTO feedback(id,session,chat_id,message_id,answer) VALUES (?,?,?,?,?)",
                            (token, sid, chat, message, answer))

    def vote(self, user, token, chat, message, value):
        with self.db:
            result = self.db.execute("""UPDATE feedback SET vote=? WHERE id=?
                AND chat_id=? AND message_id=? AND session IN
                (SELECT id FROM sessions WHERE user_id=?)""", (value, token, chat, message, user))
        return bool(result.rowcount)
