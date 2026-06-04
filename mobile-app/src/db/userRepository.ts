import {getDb} from './database';
import type {User} from '../types';

export const userRepository = {
  async insert(user: User): Promise<void> {
    const db = await getDb();
    await db.executeSql(
      `INSERT INTO users (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)`,
      [user.id, user.name, user.createdAt, user.updatedAt],
    );
  },

  async getById(id: string): Promise<User | null> {
    const db = await getDb();
    const [results] = await db.executeSql(
      'SELECT * FROM users WHERE id = ?',
      [id],
    );
    if (results.rows.length === 0) return null;
    const row = results.rows.item(0);
    return {
      id: row.id,
      name: row.name,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    };
  },

  async getAll(): Promise<User[]> {
    const db = await getDb();
    const [results] = await db.executeSql(
      'SELECT * FROM users ORDER BY created_at DESC',
    );
    const users: User[] = [];
    for (let i = 0; i < results.rows.length; i++) {
      const row = results.rows.item(i);
      users.push({
        id: row.id,
        name: row.name,
        createdAt: row.created_at,
        updatedAt: row.updated_at,
      });
    }
    return users;
  },

  async delete(id: string): Promise<void> {
    const db = await getDb();
    await db.executeSql('DELETE FROM users WHERE id = ?', [id]);
  },
};
