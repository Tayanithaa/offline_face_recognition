import {getDb} from './database';
import type {StoredEmbedding} from '../types';
import {float32ToBase64, base64ToFloat32} from '../utils/embeddingUtils';

export const embeddingRepository = {
  async insert(record: StoredEmbedding): Promise<void> {
    const db = await getDb();
    const blob = float32ToBase64(record.embedding);
    await db.executeSql(
      `INSERT INTO embeddings (id, user_id, embedding, captured_at) VALUES (?, ?, ?, ?)`,
      [record.id, record.userId, blob, record.capturedAt],
    );
  },

  async getAllForUser(userId: string): Promise<StoredEmbedding[]> {
    const db = await getDb();
    const [results] = await db.executeSql(
      'SELECT * FROM embeddings WHERE user_id = ? ORDER BY captured_at ASC',
      [userId],
    );
    const embeddings: StoredEmbedding[] = [];
    for (let i = 0; i < results.rows.length; i++) {
      const row = results.rows.item(i);
      embeddings.push({
        id: row.id,
        userId: row.user_id,
        embedding: base64ToFloat32(row.embedding),
        capturedAt: row.captured_at,
      });
    }
    return embeddings;
  },

  async getAll(): Promise<StoredEmbedding[]> {
    const db = await getDb();
    const [results] = await db.executeSql(
      'SELECT * FROM embeddings ORDER BY captured_at ASC',
    );
    const embeddings: StoredEmbedding[] = [];
    for (let i = 0; i < results.rows.length; i++) {
      const row = results.rows.item(i);
      embeddings.push({
        id: row.id,
        userId: row.user_id,
        embedding: base64ToFloat32(row.embedding),
        capturedAt: row.captured_at,
      });
    }
    return embeddings;
  },

  async deleteForUser(userId: string): Promise<void> {
    const db = await getDb();
    await db.executeSql('DELETE FROM embeddings WHERE user_id = ?', [userId]);
  },

  async countForUser(userId: string): Promise<number> {
    const db = await getDb();
    const [results] = await db.executeSql(
      'SELECT COUNT(*) as count FROM embeddings WHERE user_id = ?',
      [userId],
    );
    return results.rows.item(0).count ?? 0;
  },
};
