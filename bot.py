import asyncio
import os
import json
import numpy as np
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, InputMediaPhoto
from telegram.ext import Application, CommandHandler, MessageHandler, filters, CallbackQueryHandler, ContextTypes
from sentence_transformers import SentenceTransformer
from pdf2image import convert_from_path
from PIL import Image

BOT_TOKEN = "8771819650:AAF2gs3SqoEUds4_sEHGcFDRTqyXViIaI3Y"

# Пути на Bothost (изменяй под свои)
PDF_FOLDER = "/home/user/bot/pdfs"  # сюда загрузишь PDF
PREVIEW_FOLDER = "/home/user/bot/previews"
DB_FILE = "/home/user/bot/schemes_db.json"

os.makedirs(PREVIEW_FOLDER, exist_ok=True)

print("📚 Загрузка модели...")
model = SentenceTransformer('intfloat/multilingual-e5-small')
print("✅ Модель загружена")

# Загружаем БД
with open(DB_FILE, 'r', encoding='utf-8') as f:
    db = json.load(f)
schemes = db["schemes"]
for scheme in schemes:
    scheme["embedding"] = np.array(scheme["embedding"])
print(f"✅ Загружено {len(schemes)} схем")

def get_preview(pdf_path, scheme_id):
    preview_path = os.path.join(PREVIEW_FOLDER, f"preview_{scheme_id}.jpg")
    if os.path.exists(preview_path):
        return preview_path
    try:
        images = convert_from_path(pdf_path, first_page=1, last_page=1, dpi=80)
        if images:
            img = images[0]
            img.thumbnail((400, 600))
            img.save(preview_path, "JPEG", quality=60)
            return preview_path
    except Exception as e:
        print(f"Ошибка превью: {e}")
    return None

query_cache = {}

def smart_search(query, top_k=30):
    query_lower = query.lower()
    if query_lower in query_cache:
        query_embedding = query_cache[query_lower]
    else:
        query_embedding = model.encode(query_lower)
        query_cache[query_lower] = query_embedding
    results = []
    for scheme in schemes:
        sim = np.dot(query_embedding, scheme["embedding"])
        results.append((sim, scheme))
    results.sort(reverse=True, key=lambda x: x[0])
    return [(scheme, float(sim)) for sim, scheme in results[:top_k] if sim > 0.25]

user_data = {}

async def delete_album_messages(chat_id, message_ids, context):
    for msg_id in message_ids:
        try:
            await context.bot.delete_message(chat_id=chat_id, message_id=msg_id)
        except:
            pass

async def start(update, context):
    await update.message.reply_text(
        f"🧶 *Бот для поиска схем вязания*\n\n"
        f"📚 *В базе:* {len(schemes)} схем\n"
        f"🖼️ *Результаты приходят альбомом с превью*\n"
        f"📄 *Показываю по 3 результата* на странице\n\n"
        f"🔍 *Попробуй:* уютная кофта, тёплый свитер",
        parse_mode="Markdown"
    )

async def search(update, context):
    query = update.message.text
    user_id = update.effective_user.id

    msg = await update.message.reply_text(f"🔍 Ищу *{query}*...", parse_mode="Markdown")

    results = smart_search(query)

    if not results:
        await msg.edit_text(f"😕 *Ничего не нашлось* по запросу: {query}", parse_mode="Markdown")
        return

    if user_id in user_data:
        old = user_data[user_id]
        if 'album_msg_ids' in old and old['album_msg_ids']:
            await delete_album_messages(update.effective_chat.id, old['album_msg_ids'], context)
        if 'control_msg_id' in old and old['control_msg_id']:
            try:
                await context.bot.delete_message(chat_id=update.effective_chat.id, message_id=old['control_msg_id'])
            except:
                pass

    user_data[user_id] = {
        "query": query,
        "results": results,
        "page": 0,
        "total": len(results),
        "search_msg_id": msg.message_id,
        "album_msg_ids": [],
        "control_msg_id": None
    }

    await show_page(update, context, user_id, 0)

async def show_page(update, context, user_id, page):
    data = user_data.get(user_id)
    if not data:
        return

    results = data["results"]
    total = data["total"]
    start = page * 3
    end = min(start + 3, total)
    page_results = results[start:end]

    if data['album_msg_ids']:
        await delete_album_messages(update.effective_chat.id, data['album_msg_ids'], context)
        data['album_msg_ids'] = []
    if data['control_msg_id']:
        try:
            await context.bot.delete_message(chat_id=update.effective_chat.id, message_id=data['control_msg_id'])
        except:
            pass
        data['control_msg_id'] = None

    media_group = []
    for scheme, sim in page_results:
        pdf_path = os.path.join(PDF_FOLDER, scheme["filename"])
        preview_path = get_preview(pdf_path, scheme["id"])
        percent = int(sim * 100)
        caption = f"*{scheme['name']}*   |   🎯 {percent}%"
        if preview_path and os.path.exists(preview_path):
            with open(preview_path, 'rb') as f:
                media_group.append(InputMediaPhoto(media=f, caption=caption, parse_mode="Markdown"))

    album_msgs = []
    if media_group:
        album_msgs = await context.bot.send_media_group(chat_id=update.effective_chat.id, media=media_group)
        data['album_msg_ids'] = [msg.message_id for msg in album_msgs]

    keyboard = []
    for idx, (scheme, sim) in enumerate(page_results, start=1):
        percent = int(sim * 100)
        name = scheme["name"][:40]
        keyboard.append([InlineKeyboardButton(f"📥 {idx}. {name} ({percent}%)", callback_data=f"download_{scheme['id']}_{page}")])

    nav_buttons = []
    if page > 0:
        nav_buttons.append(InlineKeyboardButton("◀️ Назад", callback_data=f"page_{page-1}"))
    if end < total:
        nav_buttons.append(InlineKeyboardButton("Вперёд ▶️", callback_data=f"page_{page+1}"))
    if nav_buttons:
        keyboard.append(nav_buttons)
    keyboard.append([InlineKeyboardButton("❌ Отменить поиск", callback_data="cancel")])

    text = (f"🔍 *{data['query']}*\n"
            f"📊 *Найдено:* {total} схем\n"
            f"📄 *Страница:* {page+1}/{(total-1)//3+1}\n\n"
            f"👇 *Нажми на кнопку, чтобы скачать схему:*")

    control_msg = await context.bot.send_message(
        chat_id=update.effective_chat.id,
        text=text,
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup(keyboard)
    )
    data['control_msg_id'] = control_msg.message_id

    if data.get('search_msg_id'):
        try:
            await context.bot.delete_message(chat_id=update.effective_chat.id, message_id=data['search_msg_id'])
        except:
            pass
        data['search_msg_id'] = None

async def callback(update, context):
    query = update.callback_query
    await query.answer()
    user_id = update.effective_user.id
    data = query.data

    if data == "cancel":
        if user_id in user_data:
            old = user_data[user_id]
            if old.get('album_msg_ids'):
                await delete_album_messages(update.effective_chat.id, old['album_msg_ids'], context)
            if old.get('control_msg_id'):
                try:
                    await context.bot.delete_message(chat_id=update.effective_chat.id, message_id=old['control_msg_id'])
                except:
                    pass
            del user_data[user_id]
        await query.edit_message_text("❌ Поиск отменён. Напиши новый запрос!")
        return

    if data.startswith("page_"):
        page = int(data.split("_")[1])
        if user_id in user_data:
            user_data[user_id]["page"] = page
            await show_page(update, context, user_id, page)
        return

    if data.startswith("download_"):
        parts = data.split("_")
        scheme_id = int(parts[1])
        scheme = schemes[scheme_id]
        pdf_path = os.path.join(PDF_FOLDER, scheme["filename"])

        if os.path.exists(pdf_path):
            with open(pdf_path, 'rb') as f:
                await query.message.reply_document(
                    document=f,
                    filename=scheme["filename"],
                    caption=f"📄 *{scheme['name']}*",
                    parse_mode="Markdown"
                )
            await query.answer("✅ Файл отправлен!")
        else:
            await query.answer("❌ Файл не найден!", show_alert=True)

async def run():
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, search))
    app.add_handler(CallbackQueryHandler(callback))

    await app.initialize()
    await app.start()
    await app.updater.start_polling()

    print("\n✅ Бот УСПЕШНО ЗАПУЩЕН!")
    print(f"📚 В базе {len(schemes)} схем")
    await asyncio.Event().wait()

if __name__ == "__main__":
    asyncio.run(run())
