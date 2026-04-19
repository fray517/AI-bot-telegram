"""Хранение режима и истории сообщений по чатам (файл JSON)."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ChatMemoryStore:
    """Память диалога: последние сообщения user/assistant на каждый чат."""

    def __init__(
        self,
        file_path: Path,
        default_mode_key: str,
        history_limit: int,
    ) -> None:
        self._file_path = file_path
        self._default_mode_key = default_mode_key
        self._history_limit = max(1, history_limit)
        self._lock = asyncio.Lock()
        self._root: dict[str, Any] = {"chats": {}}

    @property
    def history_limit(self) -> int:
        return self._history_limit

    async def load(self) -> None:
        """Загружает данные с диска (если файла нет — начинаем с пустого)."""
        async with self._lock:
            if not self._file_path.is_file():
                self._root = {"chats": {}}
                return
            try:
                text = await asyncio.to_thread(
                    self._file_path.read_text,
                    encoding="utf-8",
                )
                data = json.loads(text)
                if not isinstance(data, dict) or "chats" not in data:
                    self._root = {"chats": {}}
                    return
                self._root = data
            except (json.JSONDecodeError, OSError) as exc:
                logger.error(
                    "Не удалось прочитать память %s: %s",
                    self._file_path,
                    exc,
                )
                self._root = {"chats": {}}

    async def _save_unlocked(self) -> None:
        def _write() -> None:
            self._file_path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(
                self._root,
                ensure_ascii=False,
                indent=2,
            )
            self._file_path.write_text(payload, encoding="utf-8")

        await asyncio.to_thread(_write)

    def _chat_key(self, chat_id: int) -> str:
        return str(chat_id)

    def _ensure_chat(self, chat_id: int) -> dict[str, Any]:
        chats: dict[str, Any] = self._root.setdefault("chats", {})
        key = self._chat_key(chat_id)
        if key not in chats:
            chats[key] = {
                "mode": self._default_mode_key,
                "messages": [],
            }
        entry = chats[key]
        if "mode" not in entry:
            entry["mode"] = self._default_mode_key
        if "messages" not in entry or not isinstance(
            entry["messages"],
            list,
        ):
            entry["messages"] = []
        return entry

    async def get_mode(self, chat_id: int) -> str:
        async with self._lock:
            chat = self._ensure_chat(chat_id)
            return str(chat["mode"])

    async def set_mode(self, chat_id: int, mode_key: str) -> None:
        async with self._lock:
            chat = self._ensure_chat(chat_id)
            chat["mode"] = mode_key
            await self._save_unlocked()

    async def clear_messages(self, chat_id: int) -> None:
        """Очищает историю сообщений (режим не меняется)."""
        async with self._lock:
            chat = self._ensure_chat(chat_id)
            chat["messages"] = []
            await self._save_unlocked()

    async def append_user_message(self, chat_id: int, text: str) -> None:
        async with self._lock:
            chat = self._ensure_chat(chat_id)
            messages: list[dict[str, Any]] = chat["messages"]
            messages.append({"role": "user", "content": text})
            self._trim(messages)
            await self._save_unlocked()

    async def append_assistant_message(self, chat_id: int, text: str) -> None:
        async with self._lock:
            chat = self._ensure_chat(chat_id)
            messages: list[dict[str, Any]] = chat["messages"]
            messages.append({"role": "assistant", "content": text})
            self._trim(messages)
            await self._save_unlocked()

    def _trim(self, messages: list[dict[str, Any]]) -> None:
        limit = self._history_limit
        if len(messages) <= limit:
            return
        del messages[0 : len(messages) - limit]

    async def get_messages_for_api(self, chat_id: int) -> list[dict[str, str]]:
        """Возвращает копию последних сообщений для OpenAI (роли и текст)."""
        async with self._lock:
            chat = self._ensure_chat(chat_id)
            raw = chat["messages"]
            result: list[dict[str, str]] = []
            for item in raw:
                if not isinstance(item, dict):
                    continue
                role = item.get("role")
                content = item.get("content")
                if role not in ("user", "assistant"):
                    continue
                if not isinstance(content, str):
                    continue
                text = content.strip()
                if not text:
                    continue
                result.append({"role": role, "content": text})
            return list(result)
