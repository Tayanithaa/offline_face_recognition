import {getDb} from './database';
import type {AuthLogEntry} from '../types';

export const authLogRepository = {
  async insert(entry: AuthLogEntry): Promise<void> {
    const db = await getDb();
    await db.executeSql(
      `INSERT INTO auth_log (id, user_id, result, confidence, timestamp, synced)
       VALUES (?, ?, ?, ?, ?, ?)`,
      [entry.id, entry.userId, entry.result, entry.confidence, entry.timestamp, entry.synced],
    );
  },

  /**
   * Returns all log entries not yet synced to AWS.
   * Used in Phase 3 to batch-upload to API Gateway → DynamoDB.
   */
  async getUnsynced(): Promise<AuthLogEntry[]> {
    const db = await getDb();
    const [results] = await db.executeSql(
      'SELECT * FROM auth_log WHERE synced = 0 ORDER BY timestamp ASC',
    );
    const entries: AuthLogEntry[] = [];
    for (let i = 0; i < results.rows.length; i++) {
      const row = results.rows.item(i);
      entries.push({
        id: row.id,
        userId: row.user_id,
        result: row.result as AuthLogEntry['result'],
        confidence: row.confidence,
        timestamp: row.timestamp,
        synced: row.synced,
      });
    }
    return entries;
  },

  async markSynced(ids: string[]): Promise<void> {
    if (ids.length === 0) return;
    const db = await getDb();
    const placeholders = ids.map(() => '?').join(', ');
    await db.executeSql(
      `UPDATE auth_log SET synced = 1 WHERE id IN (${placeholders})`,
      ids,
    );
  },

  async getRecent(limit = 20): Promise<AuthLogEntry[]> {
    const db = await getDb();
    const [results] = await db.executeSql(
      'SELECT * FROM auth_log ORDER BY timestamp DESC LIMIT ?',
      [limit],
    );
    const entries: AuthLogEntry[] = [];
    for (let i = 0; i < results.rows.length; i++) {
      const row = results.rows.item(i);
      entries.push({
        id: row.id,
        userId: row.user_id,
        result: row.result as AuthLogEntry['result'],
        confidence: row.confidence,
        timestamp: row.timestamp,
        synced: row.synced,
      });
    }
    return entries;
  },
};
