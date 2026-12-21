import json
import re
import os
import pandas as pd
import gradio as gr
import vk_api
from transformers import pipeline

print("Загружаем нейросеть Qwen. Подожди 1-2 минуты...")
pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    device=-1
)
print("Нейросеть готова!")


def extract_promises(text: str) -> dict:
    prompt = (
        "Прочитай переписку и выпиши обещания в формате JSON. "
        "Ключи: 'скидка', 'срок', 'доставка'. "
        f"Текст: {text}"
    )
    messages = [
        {"role": "system", "content": "Ты — ИИ-аудитор. Отвечай ТОЛЬКО валидным JSON."},
        {"role": "user", "content": prompt},
    ]
    output = pipe(messages, max_new_tokens=60)
    raw_result = output[0]["generated_text"][-1]["content"]
    json_match = re.search(r"\{.*\}", raw_result, re.DOTALL)
    clean_json_str = json_match.group(0) if json_match else raw_result
    return json.loads(clean_json_str)


def build_report(text: str, client_name: str, crm_discount: str) -> str:
    promises = extract_promises(text)
    lines = [
        f"📩 Текст для проверки: {text[:500]}",
        f"📊 Скидка в CRM для {client_name}: {crm_discount}%",
        "",
        "--- РЕЗУЛЬТАТ АУДИТА ---",
    ]
    alerts = []
    if promises.get("скидка") and crm_discount not in str(promises.get("скидка")):
        alerts.append(
            f"🚨 ВНИМАНИЕ! В тексте пообещали скидку {promises.get('скидка')}, "
            f"а в CRM указано {crm_discount}%"
        )
    if promises.get("срок") and promises.get("срок") != "null":
        alerts.append(
            f"🚨 ВНИМАНИЕ! Пообещали срок «{promises.get('срок')}», "
            "но в CRM дедлайн не зафиксирован!"
        )
    if alerts:
        lines.extend(alerts)
    else:
        lines.append("✅ Расхождений не найдено.")
    return "\n".join(lines)


def sheet_url_to_csv(url: str) -> str:
    url = url.strip()
    match = re.search(r"/d/([a-zA-Z0-9-_]+)", url)
    if not match:
        return url
    sheet_id = match.group(1)
    gid_match = re.search(r"[#&?]gid=(\d+)", url)
    csv_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"
    if gid_match:
        csv_url += f"&gid={gid_match.group(1)}"
    return csv_url


def get_crm_discount(client_name: str, sheet_url: str) -> str:
    csv_url = sheet_url_to_csv(sheet_url)
    df = pd.read_csv(csv_url)
    df.columns = [str(c).strip() for c in df.columns]
    client_row = df[
        df["Имя клиента"].astype(str).str.strip().str.lower() == client_name.strip().lower()
    ]
    if client_row.empty:
        raise ValueError(f"Клиент '{client_name}' не найден в таблице CRM. Проверьте написание имени.")
    return str(client_row.iloc[0]["Скидка"]).replace("%", "").strip()


def extract_text_from_file(file_path: str) -> str:
    if not file_path:
        return ""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == ".docx":
        from docx import Document
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".xlsx":
        df = pd.read_excel(file_path)
        return df.to_string()
    raise ValueError(f"Формат {ext} не поддерживается. Используйте .txt, .docx, .pdf или .xlsx")


def run_demo():
    text = "Менеджер: Здравствуйте! Согласовал для вас скидку 20%, доставим к пятнице."
    try:
        return build_report(text, "ООО Ромашка", "10")
    except Exception as e:
        return f"Ошибка: {e}"


def check_vk(vk_token, client_name, sheet_url):
    if not vk_token or not client_name or not sheet_url:
        return "Ошибка: заполните все поля (токен сообщества ВК, имя клиента, ссылку на таблицу)."
    try:
        vk_session = vk_api.VkApi(token=vk_token.strip())
        vk = vk_session.get_api()
        conversations = vk.messages.getConversations(count=1)["items"]
        if not conversations:
            return "В сообществе нет ни одного сообщения."
        last_msg = conversations[0]["last_message"]
        text = last_msg.get("text", "").strip()
        if not text:
            return "Последнее сообщение пустое (возможно, это вложение). Напишите текстовое сообщение в сообщество."
        crm_discount = get_crm_discount(client_name, sheet_url)
        return build_report(text, client_name.strip(), crm_discount)
    except Exception as e:
        return f"Ошибка: {e}"


def check_document(file_path, client_name, sheet_url):
    if not file_path or not client_name or not sheet_url:
        return "Ошибка: загрузите документ, укажите имя клиента и ссылку на таблицу."
    try:
        text = extract_text_from_file(file_path)
        if not text.strip():
            return "Не удалось извлечь текст из документа."
        crm_discount = get_crm_discount(client_name, sheet_url)
        return build_report(text, client_name.strip(), crm_discount)
    except Exception as e:
        return f"Ошибка: {e}"


with gr.Blocks(title="AI-Аудитор обещаний") as iface:
    gr.Markdown("# 🕵️‍♂️ AI-Аудитор обещаний")
    gr.Markdown(
        "Сервис сверяет обещания менеджеров с вашей базой клиентов "
        "и показывает расхождения руководителю."
    )

    with gr.Tab("🎬 Демо-режим (посмотреть сразу)"):
        gr.Markdown(
            "**В демо-режиме токен не нужен:** пример переписки уже встроен в программу. "
            "Нажмите кнопку ниже — и вы увидите, как выглядит отчёт о нарушении.\n\n"
            "Чтобы проверить переписку **вашего** сообщества ВК, перейдите на вкладку "
            "**«🔌 Проверить ВКонтакте»**. Чтобы проверить документ с компьютера — "
            "вкладка **«📄 Проверить документ»**."
        )
        demo_btn = gr.Button("Показать пример проверки", variant="primary")
        demo_output = gr.Textbox(label="Пример отчёта", lines=8)
        demo_btn.click(fn=run_demo, inputs=[], outputs=demo_output)

    with gr.Tab("🔌 Проверить ВКонтакте"):
        gr.Markdown(
            "Для проверки вашего сообщества заполните три поля ниже.\n\n"
            "**Что такое токен ВК?** Это ключ доступа вашего сообщества, а **не пароль от личной страницы**. "
            "Он создаётся в настройках сообщества: Управление → Работа с API → Создать ключ "
            "(галочки «Управление сообществом» и «Сообщения сообщества»). "
            "Ключ можно в любой момент отозвать в настройках ВК."
        )
        with gr.Row():
            vk_token = gr.Textbox(label="Токен сообщества ВК (скрыт)", type="password")
            client_name = gr.Textbox(label="Имя клиента (как в таблице)", placeholder="ООО Ромашка")
        sheet_url = gr.Textbox(
            label="Ссылка на Google Таблицу",
            placeholder="https://docs.google.com/spreadsheets/d/.../edit",
        )
        check_btn = gr.Button("Проверить новые сообщения", variant="primary")
        audit_output = gr.Textbox(label="Отчёт для руководителя", lines=8)
        check_btn.click(
            fn=check_vk,
            inputs=[vk_token, client_name, sheet_url],
            outputs=audit_output,
        )

    with gr.Tab("📄 Проверить документ"):
        gr.Markdown(
            "Загрузите документ с компьютера (`.txt`, `.docx`, `.pdf` или `.xlsx`), "
            "укажите имя клиента и ссылку на Google Таблицу. Программа извлечёт текст "
            "и проверит обещания так же, как для сообщения из ВК."
        )
        with gr.Row():
            file_input = gr.File(label="Документ (.txt, .docx, .pdf, .xlsx)", type="filepath")
            client_name_doc = gr.Textbox(label="Имя клиента (как в таблице)", placeholder="ООО Ромашка")
        sheet_url_doc = gr.Textbox(
            label="Ссылка на Google Таблицу",
            placeholder="https://docs.google.com/spreadsheets/d/.../edit",
        )
        check_doc_btn = gr.Button("Проверить документ", variant="primary")
        doc_output = gr.Textbox(label="Отчёт для руководителя", lines=8)
        check_doc_btn.click(
            fn=check_document,
            inputs=[file_input, client_name_doc, sheet_url_doc],
            outputs=doc_output,
        )

if __name__ == "__main__":
    iface.launch(inbrowser=True)