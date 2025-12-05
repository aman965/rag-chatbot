"""
Conversation Manager - Multi-turn conversation state management

Handles:
1. Session management
2. Conversation history tracking
3. Context persistence across turns
4. Excel data context retention
"""

import json
import uuid
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from typing import Optional, Any
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """Single message in conversation"""
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        return cls(
            role=data["role"],
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {})
        )


@dataclass
class ConversationSession:
    """A conversation session with history and context"""
    session_id: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    messages: list[Message] = field(default_factory=list)
    excel_file_path: Optional[str] = None
    excel_filename: Optional[str] = None
    context: dict = field(default_factory=dict)

    def add_message(self, role: str, content: str, metadata: Optional[dict] = None) -> Message:
        """Add a message to the conversation"""
        message = Message(
            role=role,
            content=content,
            metadata=metadata or {}
        )
        self.messages.append(message)
        self.updated_at = datetime.now(timezone.utc)
        return message

    def get_history(self, last_n: Optional[int] = None) -> list[dict]:
        """Get conversation history as list of dicts"""
        messages = self.messages[-last_n:] if last_n else self.messages
        return [m.to_dict() for m in messages]

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "messages": [m.to_dict() for m in self.messages],
            "excel_file_path": self.excel_file_path,
            "excel_filename": self.excel_filename,
            "context": self.context
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ConversationSession":
        return cls(
            session_id=data["session_id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            messages=[Message.from_dict(m) for m in data.get("messages", [])],
            excel_file_path=data.get("excel_file_path"),
            excel_filename=data.get("excel_filename"),
            context=data.get("context", {})
        )


class ConversationManager:
    """
    Manages conversation sessions and state.

    Features:
    - Session creation and retrieval
    - Conversation history tracking
    - Excel context persistence
    - Session persistence to disk
    - TTL-based session cleanup
    """

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        session_ttl_hours: int = 24,
        max_history_length: int = 50
    ):
        """
        Initialize conversation manager.

        Args:
            storage_dir: Directory for persisting sessions
            session_ttl_hours: Session time-to-live in hours
            max_history_length: Maximum messages to keep in memory
        """
        self.storage_dir = Path(storage_dir) if storage_dir else Path("./data/conversations")
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.session_ttl = timedelta(hours=session_ttl_hours)
        self.max_history_length = max_history_length

        # In-memory session cache
        self._sessions: dict[str, ConversationSession] = {}

        # Load existing sessions
        self._load_sessions()

    def _load_sessions(self) -> None:
        """Load sessions from disk"""
        try:
            for file_path in self.storage_dir.glob("*.json"):
                try:
                    with open(file_path, "r") as f:
                        data = json.load(f)
                        session = ConversationSession.from_dict(data)

                        # Check if session is still valid
                        if self._is_session_valid(session):
                            self._sessions[session.session_id] = session
                        else:
                            # Clean up expired session file
                            file_path.unlink()

                except Exception as e:
                    logger.warning(f"Failed to load session from {file_path}: {e}")

            logger.info(f"Loaded {len(self._sessions)} active sessions")

        except Exception as e:
            logger.error(f"Failed to load sessions: {e}")

    def _is_session_valid(self, session: ConversationSession) -> bool:
        """Check if session is still within TTL"""
        age = datetime.now(timezone.utc) - session.updated_at
        return age < self.session_ttl

    def _save_session(self, session: ConversationSession) -> None:
        """Persist session to disk"""
        try:
            file_path = self.storage_dir / f"{session.session_id}.json"
            with open(file_path, "w") as f:
                json.dump(session.to_dict(), f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save session {session.session_id}: {e}")

    def create_session(self, session_id: Optional[str] = None) -> ConversationSession:
        """
        Create a new conversation session.

        Args:
            session_id: Optional custom session ID

        Returns:
            New ConversationSession
        """
        if session_id is None:
            session_id = f"session-{uuid.uuid4().hex[:12]}"

        session = ConversationSession(session_id=session_id)
        self._sessions[session_id] = session
        self._save_session(session)

        logger.info(f"Created new session: {session_id}")
        return session

    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Get an existing session by ID.

        Args:
            session_id: Session ID to retrieve

        Returns:
            ConversationSession if found and valid, None otherwise
        """
        session = self._sessions.get(session_id)

        if session and self._is_session_valid(session):
            return session

        # Try to load from disk if not in memory
        file_path = self.storage_dir / f"{session_id}.json"
        if file_path.exists():
            try:
                with open(file_path, "r") as f:
                    data = json.load(f)
                    session = ConversationSession.from_dict(data)

                    if self._is_session_valid(session):
                        self._sessions[session_id] = session
                        return session
            except Exception as e:
                logger.error(f"Failed to load session {session_id}: {e}")

        return None

    def get_or_create_session(self, session_id: Optional[str] = None) -> ConversationSession:
        """
        Get existing session or create new one.

        Args:
            session_id: Optional session ID

        Returns:
            Existing or new ConversationSession
        """
        if session_id:
            session = self.get_session(session_id)
            if session:
                return session

        return self.create_session(session_id)

    def add_user_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[dict] = None
    ) -> Message:
        """
        Add a user message to session.

        Args:
            session_id: Session ID
            content: Message content
            metadata: Optional metadata

        Returns:
            Created Message
        """
        session = self.get_or_create_session(session_id)
        message = session.add_message("user", content, metadata)

        # Trim history if needed
        self._trim_history(session)

        self._save_session(session)
        return message

    def add_assistant_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[dict] = None
    ) -> Message:
        """
        Add an assistant message to session.

        Args:
            session_id: Session ID
            content: Message content
            metadata: Optional metadata (citations, confidence, etc.)

        Returns:
            Created Message
        """
        session = self.get_or_create_session(session_id)
        message = session.add_message("assistant", content, metadata)

        self._trim_history(session)
        self._save_session(session)
        return message

    def _trim_history(self, session: ConversationSession) -> None:
        """Trim conversation history to max length"""
        if len(session.messages) > self.max_history_length:
            # Keep most recent messages
            session.messages = session.messages[-self.max_history_length:]

    def set_excel_context(
        self,
        session_id: str,
        file_path: str,
        filename: str
    ) -> None:
        """
        Set Excel file context for session.

        Args:
            session_id: Session ID
            file_path: Path to Excel file
            filename: Original filename
        """
        session = self.get_or_create_session(session_id)
        session.excel_file_path = file_path
        session.excel_filename = filename
        session.updated_at = datetime.now(timezone.utc)
        self._save_session(session)

    def get_excel_dataframe(self, session_id: str) -> Optional[pd.DataFrame]:
        """
        Load Excel DataFrame for session.

        Args:
            session_id: Session ID

        Returns:
            DataFrame if Excel context exists, None otherwise
        """
        session = self.get_session(session_id)
        if not session or not session.excel_file_path:
            return None

        try:
            file_path = Path(session.excel_file_path)
            if file_path.exists():
                ext = file_path.suffix.lower()
                if ext == ".csv":
                    return pd.read_csv(file_path)
                else:
                    return pd.read_excel(file_path)
        except Exception as e:
            logger.error(f"Failed to load Excel for session {session_id}: {e}")

        return None

    def update_context(
        self,
        session_id: str,
        key: str,
        value: Any
    ) -> None:
        """
        Update session context.

        Args:
            session_id: Session ID
            key: Context key
            value: Context value (must be JSON-serializable)
        """
        session = self.get_or_create_session(session_id)
        session.context[key] = value
        session.updated_at = datetime.now(timezone.utc)
        self._save_session(session)

    def get_context(self, session_id: str, key: str, default: Any = None) -> Any:
        """
        Get value from session context.

        Args:
            session_id: Session ID
            key: Context key
            default: Default value if key not found

        Returns:
            Context value or default
        """
        session = self.get_session(session_id)
        if not session:
            return default
        return session.context.get(key, default)

    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session.

        Args:
            session_id: Session ID to delete

        Returns:
            True if deleted, False if not found
        """
        if session_id in self._sessions:
            del self._sessions[session_id]

        file_path = self.storage_dir / f"{session_id}.json"
        if file_path.exists():
            file_path.unlink()
            logger.info(f"Deleted session: {session_id}")
            return True

        return False

    def cleanup_expired_sessions(self) -> int:
        """
        Remove expired sessions.

        Returns:
            Number of sessions cleaned up
        """
        expired = []
        for session_id, session in self._sessions.items():
            if not self._is_session_valid(session):
                expired.append(session_id)

        for session_id in expired:
            self.delete_session(session_id)

        logger.info(f"Cleaned up {len(expired)} expired sessions")
        return len(expired)

    def list_sessions(self) -> list[dict]:
        """
        List all active sessions.

        Returns:
            List of session summaries
        """
        summaries = []
        for session_id, session in self._sessions.items():
            if self._is_session_valid(session):
                summaries.append({
                    "session_id": session.session_id,
                    "created_at": session.created_at.isoformat(),
                    "updated_at": session.updated_at.isoformat(),
                    "message_count": len(session.messages),
                    "has_excel": session.excel_file_path is not None,
                    "excel_filename": session.excel_filename
                })

        return summaries
