"""
Точка входа Telegram-бота: обработчики, OpenAI и запуск polling.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import sys
from typing import Any

import aiohttp
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramNetworkError
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from openai import APIError, AsyncOpenAI

import config
from config import load_env
from memory import ChatMemoryStore

# ---------------------------------------------------------------------------
# Логирование
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Утилиты (промпты, OpenAI, Telegram)
# ---------------------------------------------------------------------------

_PROMPTS_DATA: dict[str, Any] = {}
_MEMORY: ChatMemoryStore | None = None
_OPENAI: AsyncOpenAI | None = None

TELEGRAM_MAX_MESSAGE_LEN = 4096
TELEGRAM_MAX_CAPTION_LEN = 1024
IMAGE_DOWNLOAD_TIMEOUT_SEC = 120


def _reload_prompts() -> None:
    """Читает `prompts.json` в память процесса."""
    global _PROMPTS_DATA
    _PROMPTS_DATA = config.load_prompts_config(config.PROMPTS_FILE)


def _get_default_mode_key() -> str:
    raw = _PROMPTS_DATA.get("default_prompt", "assistant")
    return str(raw)


def _get_prompts_map() -> dict[str, Any]:
    prompts = _PROMPTS_DATA.get("prompts", {})
    if not isinstance(prompts, dict):
        return {}
    return prompts


def _system_prompt_for_mode(mode_key: str) -> str:
    prompts = _get_prompts_map()
    entry = prompts.get(mode_key)
    if not isinstance(entry, dict):
        return ""
    sp = entry.get("system_prompt", "")
    return sp if isinstance(sp, str) else ""


def _normalize_mode_key(mode_key: str) -> str:
    prompts = _get_prompts_map()
    if mode_key in prompts:
        return mode_key
    fallback = _get_default_mode_key()
    if fallback in prompts:
        return fallback
    if prompts:
        return next(iter(prompts))
    return mode_key


def _format_mode_list_text() -> str:
    lines: list[str] = ["Доступные режимы:", ""]
    for key, meta in _get_prompts_map().items():
        if not isinstance(meta, dict):
            continue
        name = meta.get("name", key)
        desc = meta.get("description", "")
        lines.append(f"• <b>{name}</b> (<code>{key}</code>)")
        if isinstance(desc, str) and desc.strip():
            lines.append(f"  {desc}")
        lines.append("")
    lines.append("Выберите режим кнопкой ниже или командой повторно.")
    return "\n".join(lines).strip()


def _mode_keyboard() -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for key, meta in _get_prompts_map().items():
        if not isinstance(meta, dict):
            continue
        title = str(meta.get("name", key))
        callback_data = f"mode:{key}"
        if len(callback_data.encode("utf-8")) > 64:
            logger.warning("Слишком длинный callback для режима %s", key)
            continue
        row.append(
            InlineKeyboardButton(text=title, callback_data=callback_data),
        )
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def _call_openai_chat(
    system_text: str,
    history: list[dict[str, str]],
) -> str:
    if _OPENAI is None:
        raise RuntimeError("Клиент OpenAI не инициализирован")
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_text},
    ]
    messages.extend(history)
    response = await _OPENAI.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=messages,
    )
    choice = response.choices[0].message
    content = choice.content
    if not content:
        return ""
    return content.strip()


async def _send_long_text(message: Message, text: str) -> None:
    """Дробит ответ на части до лимита Telegram."""
    if not text:
        await message.answer("Пустой ответ модели.")
        return
    chunk_size = TELEGRAM_MAX_MESSAGE_LEN
    for i in range(0, len(text), chunk_size):
        part = text[i : i + chunk_size]
        await message.answer(part)


def _image_generation_kwargs(prompt: str) -> dict[str, Any]:
    """Параметры Images API: quality только для моделей, где он поддерживается."""
    params: dict[str, Any] = {
        "model": config.OPENAI_IMAGE_MODEL,
        "prompt": prompt,
        "response_format": "url",
        "size": config.OPENAI_IMAGE_SIZE,
    }
    model_l = config.OPENAI_IMAGE_MODEL.lower()
    if "dall-e-3" in model_l or "gpt-image" in model_l:
        params["quality"] = config.OPENAI_IMAGE_QUALITY
    return params


async def _download_image_from_url(url: str) -> bytes:
    timeout = aiohttp.ClientTimeout(total=IMAGE_DOWNLOAD_TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        async with http.get(url) as resp:
            resp.raise_for_status()
            return await resp.read()


async def _generate_openai_image(prompt: str) -> tuple[bytes, str | None]:
    """Возвращает байты PNG/JPEG/WebP и опционально уточнённый промпт от API."""
    if _OPENAI is None:
        raise RuntimeError("Клиент OpenAI не инициализирован")
    response = await _OPENAI.images.generate(
        **_image_generation_kwargs(prompt),
    )
    if not response.data:
        raise RuntimeError("Пустой ответ Images API")
    item = response.data[0]
    revised = getattr(item, "revised_prompt", None)
    revised_text = revised if isinstance(revised, str) else None

    url = getattr(item, "url", None)
    if isinstance(url, str) and url.strip():
        data = await _download_image_from_url(url)
        return data, revised_text

    b64 = getattr(item, "b64_json", None)
    if isinstance(b64, str) and b64.strip():
        raw = base64.b64decode(b64)
        return raw, revised_text

    raise RuntimeError("В ответе нет ни url, ни b64_json")


def _truncate_caption(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Обработчики
# ---------------------------------------------------------------------------

router = Router()


@router.message(Command("start"))
async def cmd_start(message: Message) -> None:
    await message.answer(
        "Привет! Я бот с памятью диалога и переключаемыми режимами.\n\n"
        "Команды:\n"
        "/mode — выбрать режим (промпт)\n"
        "/reset — очистить историю сообщений\n"
        "/image или /img — сгенерировать картинку по описанию\n"
        "Пример: <code>/image кот в космосе</code>\n",
        parse_mode=ParseMode.HTML,
    )


@router.message(Command(commands=["image", "img"]))
async def cmd_image(message: Message, command: CommandObject) -> None:
    if _OPENAI is None:
        await message.answer("Клиент OpenAI недоступен.")
        return
    raw = (command.args or "").strip()
    if not raw:
        await message.answer(
            "Опишите картинку после команды.\n"
            "Пример: /image закат над морем, акварель",
        )
        return

    await message.bot.send_chat_action(
        chat_id=message.chat.id,
        action=ChatAction.UPLOAD_PHOTO,
    )

    try:
        image_bytes, revised = await _generate_openai_image(raw)
    except APIError as exc:
        logger.exception("Ошибка OpenAI Images API")
        await message.answer(
            "Не удалось сгенерировать изображение.\n"
            f"Детали: {exc}",
        )
        return
    except Exception:
        logger.exception("Ошибка при генерации изображения")
        await message.answer("Ошибка при генерации или загрузке изображения.")
        return

    caption: str | None = None
    if revised and revised.strip():
        cap = f"Уточнённый промпт: {revised.strip()}"
        caption = _truncate_caption(cap, TELEGRAM_MAX_CAPTION_LEN)

    photo = BufferedInputFile(image_bytes, filename="openai.png")
    await message.answer_photo(photo, caption=caption)


@router.message(Command("mode"))
async def cmd_mode(message: Message) -> None:
    await message.answer(
        _format_mode_list_text(),
        parse_mode=ParseMode.HTML,
        reply_markup=_mode_keyboard(),
    )


@router.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    if _MEMORY is None:
        await message.answer("Память недоступна.")
        return
    chat_id = message.chat.id
    await _MEMORY.clear_messages(chat_id)
    await message.answer("История диалога очищена.")


@router.callback_query(F.data.startswith("mode:"))
async def cb_select_mode(callback: CallbackQuery) -> None:
    if _MEMORY is None or callback.data is None:
        await callback.answer("Ошибка памяти.", show_alert=True)
        return
    parts = callback.data.split(":", 1)
    if len(parts) != 2 or parts[0] != "mode" or not parts[1].strip():
        await callback.answer("Некорректные данные.", show_alert=True)
        return
    mode_key = parts[1].strip()
    prompts = _get_prompts_map()
    if mode_key not in prompts:
        await callback.answer("Неизвестный режим.", show_alert=True)
        return
    chat_id = callback.message.chat.id if callback.message else 0
    await _MEMORY.set_mode(chat_id, mode_key)
    meta = prompts.get(mode_key, {})
    name = meta.get("name", mode_key) if isinstance(meta, dict) else mode_key
    await callback.answer(f"Режим: {name}", show_alert=False)
    if callback.message:
        await callback.message.answer(
            f"Текущий режим: <b>{name}</b> (<code>{mode_key}</code>)",
            parse_mode=ParseMode.HTML,
        )


@router.message(F.text & ~F.text.startswith("/"))
async def handle_text(message: Message) -> None:
    if not message.text or _MEMORY is None or _OPENAI is None:
        return
    chat_id = message.chat.id
    user_text = message.text.strip()
    if not user_text:
        return

    mode_key = _normalize_mode_key(await _MEMORY.get_mode(chat_id))
    system_prompt = _system_prompt_for_mode(mode_key)
    if not system_prompt:
        await message.answer(
            "Для выбранного режима не задан system_prompt в prompts.json.",
        )
        return

    await _MEMORY.append_user_message(chat_id, user_text)
    history = await _MEMORY.get_messages_for_api(chat_id)

    try:
        answer = await _call_openai_chat(system_prompt, history)
    except APIError as exc:
        logger.exception("Ошибка OpenAI API")
        await message.answer(
            "Не удалось получить ответ от модели. Попробуйте позже.\n"
            f"Детали: {exc}",
        )
        return
    except Exception:
        logger.exception("Неожиданная ошибка при запросе к OpenAI")
        await message.answer("Внутренняя ошибка при обращении к модели.")
        return

    await _MEMORY.append_assistant_message(chat_id, answer)
    await _send_long_text(message, answer)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


async def main() -> None:
    global _MEMORY, _OPENAI

    load_env()
    _reload_prompts()
    default_mode = _normalize_mode_key(_get_default_mode_key())
    _MEMORY = ChatMemoryStore(
        config.MEMORY_FILE,
        default_mode_key=default_mode,
        history_limit=config.HISTORY_LIMIT,
    )
    await _MEMORY.load()

    if not config.TELEGRAM_BOT_TOKEN:
        logger.error("Не задан TELEGRAM_BOT_TOKEN в .env")
        sys.exit(1)
    if not config.OPENAI_API_KEY:
        logger.error("Не задан OPENAI_API_KEY в .env")
        sys.exit(1)

    _OPENAI = AsyncOpenAI(api_key=config.OPENAI_API_KEY)

    session = (
        AiohttpSession(proxy=config.TELEGRAM_PROXY)
        if config.TELEGRAM_PROXY
        else None
    )
    if config.TELEGRAM_PROXY:
        logger.info("Для Telegram API задан TELEGRAM_PROXY")

    dp = Dispatcher()
    dp.include_router(router)

    logger.info(
        "Бот запущен. Чат: %s, изображения: %s",
        config.OPENAI_MODEL,
        config.OPENAI_IMAGE_MODEL,
    )
    try:
        async with Bot(
            token=config.TELEGRAM_BOT_TOKEN,
            session=session,
        ) as bot:
            await dp.start_polling(bot)
    except TelegramNetworkError as exc:
        logger.error(
            "Нет доступа к api.telegram.org (сеть или блокировка): %s",
            exc,
        )
        logger.error(
            "Проверьте интернет, VPN, брандмауэр Windows и антивирус. "
            "Если Telegram блокируется — укажите в .env переменную "
            "TELEGRAM_PROXY (HTTP-прокси до api.telegram.org), например "
            "TELEGRAM_PROXY=http://127.0.0.1:8080",
        )
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
