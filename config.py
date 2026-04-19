"""Загрузка окружения и настройки бота."""

import json
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_BASE_DIR = Path(__file__).resolve().parent


def load_env() -> None:
    """Подгружает переменные из `.env` в корне проекта."""
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)
    if not env_path.is_file():
        logger.warning("Файл .env не найден по пути %s", env_path)


def _read_env_str(key: str, default: str = "") -> str:
    value = os.getenv(key, default)
    return value.strip() if value else default


def _read_env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning(
            "Некорректное целое для %s=%r, используется %s",
            key,
            raw,
            default,
        )
        return default


def _memory_file_path() -> Path:
    raw = _read_env_str("MEMORY_FILE", "memory_data.json")
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    return (_BASE_DIR / path).resolve()


load_env()

TELEGRAM_BOT_TOKEN: str = _read_env_str("TELEGRAM_BOT_TOKEN")
# HTTP(S)-прокси для запросов к api.telegram.org (если прямой доступ закрыт).
TELEGRAM_PROXY: str = _read_env_str("TELEGRAM_PROXY")
OPENAI_API_KEY: str = _read_env_str("OPENAI_API_KEY")
OPENAI_MODEL: str = _read_env_str("OPENAI_MODEL", "gpt-5-mini")
# Генерация изображений (Images API), см. документацию OpenAI по модели и размеру.
OPENAI_IMAGE_MODEL: str = _read_env_str("OPENAI_IMAGE_MODEL", "dall-e-3")
OPENAI_IMAGE_SIZE: str = _read_env_str("OPENAI_IMAGE_SIZE", "1024x1024")
OPENAI_IMAGE_QUALITY: str = _read_env_str("OPENAI_IMAGE_QUALITY", "standard")
MEMORY_FILE: Path = _memory_file_path()
PROMPTS_FILE: Path = _BASE_DIR / "prompts.json"
HISTORY_LIMIT: int = _read_env_int("HISTORY_LIMIT", 5)


def load_prompts_config(path: Path | None = None) -> dict[str, Any]:
    """Читает `prompts.json` и возвращает словарь с режимами."""
    file_path = path or PROMPTS_FILE
    with file_path.open(encoding="utf-8") as f:
        return json.load(f)
