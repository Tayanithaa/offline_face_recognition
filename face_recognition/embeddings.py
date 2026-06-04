"""
Embedding Store
Handles persistent storage and retrieval of face embeddings using numpy.
Embeddings are saved as .npz files in the embeddings/ directory.
"""

import os
import numpy as np
from typing import Dict, List, Optional, Tuple


class EmbeddingStore:
    """
    Manages face embeddings on disk.

    Each registered user has a .npz file under `embeddings_dir` containing
    one or more 128-d embedding vectors produced by MobileFaceNet.
    """

    def __init__(self, embeddings_dir: str = "embeddings"):
        """
        Args:
            embeddings_dir: Directory where .npz embedding files are stored.
        """
        self.embeddings_dir = embeddings_dir
        os.makedirs(embeddings_dir, exist_ok=True)

    def _path_for(self, user_id: str) -> str:
        return os.path.join(self.embeddings_dir, f"{user_id}.npz")

    def save(self, user_id: str, embeddings: np.ndarray) -> None:
        """
        Persist embeddings for a user.

        Args:
            user_id:    Unique identifier (alphanumeric + underscores).
            embeddings: Array of shape (N, 128) — N face embeddings.
        """
        if embeddings.ndim == 1:
            embeddings = embeddings[np.newaxis, :]   # ensure 2-D
        np.savez_compressed(self._path_for(user_id), embeddings=embeddings)

    def load(self, user_id: str) -> Optional[np.ndarray]:
        """
        Load stored embeddings for a user.

        Returns:
            Array of shape (N, 128), or None if user not found.
        """
        path = self._path_for(user_id)
        if not os.path.exists(path):
            return None
        data = np.load(path)
        return data["embeddings"]

    def append(self, user_id: str, new_embedding: np.ndarray) -> np.ndarray:
        """
        Append a single embedding to an existing user record.

        Args:
            new_embedding: 1-D array of shape (128,).

        Returns:
            The updated embedding array of shape (N, 128).
        """
        existing = self.load(user_id)
        new_embedding = np.atleast_2d(new_embedding)
        if existing is None:
            updated = new_embedding
        else:
            updated = np.vstack([existing, new_embedding])
        self.save(user_id, updated)
        return updated

    def delete(self, user_id: str) -> bool:
        """
        Remove a user's embeddings from disk.

        Returns:
            True if deleted, False if not found.
        """
        path = self._path_for(user_id)
        if os.path.exists(path):
            os.remove(path)
            return True
        return False

    def list_users(self) -> List[str]:
        """Return all registered user IDs."""
        return [
            f[:-4]  # strip .npz
            for f in os.listdir(self.embeddings_dir)
            if f.endswith(".npz")
        ]

    def load_all(self) -> Dict[str, np.ndarray]:
        """
        Load every user's embeddings into a dict.

        Returns:
            {user_id: np.ndarray of shape (N, 128)}
        """
        return {uid: self.load(uid) for uid in self.list_users()}
