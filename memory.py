"""Long-term memory: lessons from past runs, recalled by column-name overlap."""
import json
import sqlite3


class Memory:
    def __init__(self, path="memory.db"):
        self.path = path
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS lessons(task TEXT, columns TEXT, lesson TEXT)")

    def _db(self):
        return sqlite3.connect(self.path)

    def remember(self, task, columns, lesson):
        with self._db() as db:
            db.execute("INSERT INTO lessons VALUES (?,?,?)",
                       (task, json.dumps(list(columns)), json.dumps(lesson, default=str)))

    def recall(self, task, columns, k=3):
        with self._db() as db:
            rows = db.execute("SELECT columns, lesson FROM lessons WHERE task=?", (task,)).fetchall()
        new, scored = set(columns), []
        for cols, lesson in rows:
            old = set(json.loads(cols))
            overlap = len(new & old) / max(len(new | old), 1)
            if overlap > 0.3:
                scored.append((overlap, json.loads(lesson)))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [lesson for _, lesson in scored[:k]]
