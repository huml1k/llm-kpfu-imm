import os
import re
import sys
import time
import uuid
from pathlib import Path

from agent import Router, post, reply
from memory import Memory
from sources import SCHEDULE, vector


def keyboard(*options):
    return {"inline_keyboard": [[{"text": label, "callback_data": data}
                                 for label, data in options]]}


class Bot:
    def __init__(self):
        state = Path(os.getenv("STATE_DIR", "state"))
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.memory = Memory(state / "bot.sqlite3")
        self.router = Router(os.environ["OPENROUTER_API_KEY"],
                             os.getenv("OPENROUTER_MODEL", "openrouter/free"),
                             state / "log.jsonl")
        self.endpoint = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"]
        self.teachers = {int(v) for v in os.getenv("TEACHER_IDS", "").split(",") if v.strip()}

    def api(self, method, **payload):
        result = post(f"{self.endpoint}/{method}", payload, timeout=30)
        if not result.get("ok"):
            raise ValueError("Telegram API rejected the request")
        return result["result"]

    def send(self, chat, text, markup=None):
        options = {"reply_markup": markup} if markup else {}
        return self.api("sendMessage", chat_id=chat, text=text[:4000],
                        link_preview_options={"is_disabled": True}, **options)

    def callback(self, query):
        msg = query.get("message", {})
        chat = msg.get("chat", {}).get("id")
        user = query["from"]["id"]
        data = query.get("data", "")
        result = "Кнопка больше не действует."
        if chat == user and msg.get("chat", {}).get("type") == "private":
            if re.fullmatch(r"confirm:[a-f0-9]{16}", data):
                action = self.memory.confirm(user, data.split(":")[1])
                if action:
                    result = "Данные удалены." if action == "delete" else "Профиль сохранён."
                    self.send(chat, result)
            elif re.fullmatch(r"vote:[a-f0-9]{20}:[01]", data):
                _, token, vote = data.split(":")
                if self.memory.vote(user, token, chat, msg["message_id"], int(vote)):
                    result = "Оценка сохранена."
        self.api("answerCallbackQuery", callback_query_id=query["id"], text=result)

    def command(self, user, cmd, arg):
        if cmd in ("/start", "/help"):
            self.send(user, "Бот мехмата КФУ. Спросите: «Какие пары у 05-601 в понедельник?» "
                      "или «Где находится деканат?»\n\n"
                      "/new — новый диалог\n/profile — показать профиль\n"
                      "/remember group 05-601 — предложить сохранение группы\n"
                      "/remember course 1 — курс\n/remember subject Алгебра — предмет\n"
                      "/delete — запросить удаление данных")
        elif cmd == "/new":
            self.memory.session(user, new=True)
            self.send(user, "Начат новый диалог.")
        elif cmd == "/profile":
            profile = self.memory.profile(user)
            self.send(user, "\n".join(f"{k}: {v}" for k, v in profile.items()) or "Профиль пуст.")
        elif cmd == "/delete":
            token = self.memory.pending(user, "delete")
            self.send(user, "Удалить историю, профиль и оценки из базы бота?",
                      keyboard(("Удалить", "confirm:" + token)))
        elif cmd == "/remember":
            field, _, value = arg.partition(" ")
            value = value.strip()
            valid = (field == "group" and value in SCHEDULE["groups"]
                     or field == "course" and value in "1 2 3 4 5".split()
                     or field == "subject" and re.fullmatch(r"[а-яёА-ЯЁa-zA-Z0-9 .()/-]{2,64}", value)
                     and vector(value))
            if not valid:
                self.send(user, "Укажите группу из расписания, курс от 1 до 5 или название предмета.")
                return
            current = self.memory.profile(user)
            group, course = current.get("group"), current.get("course")
            if field == "group" and current.get("course"):
                course = str(SCHEDULE["groups"][value])
                fields = {"group": value, "course": course}
            elif field == "course" and group and str(SCHEDULE["groups"][group]) != value:
                self.send(user, f"У группы {group} в снимке указан курс {SCHEDULE['groups'][group]}. "
                          "Уточните группу или курс.")
                return
            else:
                fields = {field: value}
            token = self.memory.pending(user, fields)
            changes = ", ".join(f"{k}: {current[k]} → {v}" if k in current else f"{k}: {v}"
                                for k, v in fields.items())
            self.send(user, f"Сохранить в профиле на 180 дней?\n{changes}",
                      keyboard(("Подтвердить", "confirm:" + token)))
        else:
            self.send(user, "Доступные команды — /help.")

    def update(self, update):
        if "callback_query" in update:
            self.callback(update["callback_query"])
            return
        msg = update.get("message", {})
        chat = msg.get("chat", {})
        user = msg.get("from", {}).get("id")
        question = msg.get("text", "").strip()
        if chat.get("type") != "private" or user != chat.get("id") or not question:
            return
        if question.startswith("/"):
            cmd, _, arg = question.partition(" ")
            self.command(user, cmd.split("@", 1)[0], arg)
            return
        if len(question) > 1600:
            self.send(user, "Сократите вопрос до 1600 символов.")
            return
        if not self.memory.allow_request(user):
            self.router.audit(event="rate_limit")
            self.send(user, "Подождите несколько секунд перед следующим вопросом.")
            return
        role = "teacher" if user in self.teachers else "student"
        sid = self.memory.session(user)
        summary, history = self.memory.history(sid, self.router.summarize)
        answer = reply(self.router, question, role, self.memory.profile(user), history, summary)
        text = answer["answer"]
        for source in answer["sources"]:
            addition = f"\n• {source['label']}"
            if source.get("url"):
                addition += f"\n{source['url']}"
            if len(text) + len(addition) > 3990:
                break
            text += addition
        token = uuid.uuid4().hex[:20]
        sent = self.send(user, text, keyboard(("Правильно", f"vote:{token}:1"),
                                              ("Неправильно", f"vote:{token}:0")))
        self.memory.save(sid, question, answer["answer"])
        self.memory.register_feedback(token, sid, user, sent["message_id"], text)
        self.router.audit(event="answer", found=answer["found"], source_count=len(answer["sources"]))

    def run(self):
        offset = 0
        while True:
            try:
                self.memory.cleanup()
                updates = self.api("getUpdates", offset=offset, limit=10, timeout=20,
                                   allowed_updates=["message", "callback_query"])
                for update in updates:
                    try:
                        self.update(update)
                    except (OSError, KeyError, TypeError, ValueError) as error:
                        self.router.audit(event="update_error", kind=type(error).__name__)
                    offset = update["update_id"] + 1
            except (OSError, KeyError, ValueError) as error:
                self.router.audit(event="poll_error", kind=type(error).__name__)
                time.sleep(3)


if __name__ == "__main__":
    try:
        Bot().run()
    except KeyError as error:
        sys.exit(f"Требуется переменная окружения {error.args[0]}")
