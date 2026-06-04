import SQLite from 'react-native-sqlite-storage';

SQLite.enablePromise(true);

let _db: SQLite.SQLiteDatabase | null = null;

export async function getDb(): Promise<SQLite.SQLiteDatabase> {
  if (!_db) throw new Error('[Database] Not initialised. Call initDatabase() first.');
  return _db;
}

/**
 * initDatabase
 *
 * Opens the SQLite database and runs the schema migration.
 * Call once in App.tsx on startup.
 *
 * Schema:
 *   users        — user profiles
 *   embeddings   — Float32 BLOB embeddings (512-d = 2048 bytes each)
 *   auth_log     — per-attempt audit log with AWS sync flag (Phase 3)
 */
export async function initDatabase(): Promise<void> {
  _db = await SQLite.openDatabase({
    name: 'secure_face_auth.db',
    location: 'default',
  });

  await _db.executeSql(`PRAGMA journal_mode = WAL;`);
  await _db.executeSql(`PRAGMA foreign_keys = ON;`);

  await _db.executeSql(`
    CREATE TABLE IF NOT EXISTS users (
      id          TEXT PRIMARY KEY,
      name        TEXT NOT NULL,
      created_at  INTEGER NOT NULL,
      updated_at  INTEGER NOT NULL
    );
  `);

  await _db.executeSql(`
    CREATE TABLE IF NOT EXISTS embeddings (
      id          TEXT PRIMARY KEY,
      user_id     TEXT NOT NULL,
      embedding   TEXT NOT NULL,
      captured_at INTEGER NOT NULL,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
  `);

  await _db.executeSql(`
    CREATE TABLE IF NOT EXISTS auth_log (
      id          TEXT PRIMARY KEY,
      user_id     TEXT,
      result      TEXT NOT NULL,
      confidence  REAL,
      timestamp   INTEGER NOT NULL,
      synced      INTEGER NOT NULL DEFAULT 0
    );
  `);

  await _db.executeSql(`
    CREATE INDEX IF NOT EXISTS idx_embeddings_user_id ON embeddings (user_id);
  `);
  await _db.executeSql(`
    CREATE INDEX IF NOT EXISTS idx_auth_log_synced ON auth_log (synced);
  `);

  console.log('[Database] Schema ready.');
}
