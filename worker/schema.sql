-- One row per AI call that the proxy forwarded. No prompt text and no answers are stored.
CREATE TABLE IF NOT EXISTS calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,                 -- UTC time
  day TEXT NOT NULL,                -- UTC date, for the daily caps
  client TEXT NOT NULL,             -- SHA-256 of the caller's IP, first 16 hex characters (never the IP itself)
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  status INTEGER NOT NULL,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  ms INTEGER
);
CREATE INDEX IF NOT EXISTS calls_day ON calls(day);
CREATE INDEX IF NOT EXISTS calls_day_client ON calls(day, client);
