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


def parse_clients_txt(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            low = line.lower()
            if "имя" in low and "скидк" in low:
                continue
            parts = None
            for sep in [";", "\t", ","]:
                if sep in line:
                    parts = [p.strip() for p in line.split(sep)]
                    break
            if not parts:
                parts = [line]
            name = parts[0]
            discount = parts[1] if len(parts) > 1 else "0"
            deadline = parts[2] if len(parts) > 2 else ""
            rows.append({"Имя клиента": name, "Скидка": discount, "Срок": deadline})
    if not rows:
        raise ValueError("В текстовом файле не найдено строк с данными клиентов.")
    return pd.DataFrame(rows)


def read_clients_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsx":
        return pd.read_excel(path)
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".txt":
        return parse_clients_txt(path)
    if ext == ".xls":
        raise ValueError("Формат .xls не поддерживается. Сохраните файл как .xlsx.")
    raise ValueError(f"Формат {ext} не поддерживается. Используйте .xlsx, .csv или .txt.")


def load_clients_df(source_type: str, sheet_url: str, file_obj, manual_df) -> pd.DataFrame:
    if source_type == "Google Таблица":
        if not sheet_url or not sheet_url.strip():
            raise ValueError("Укажите ссылку на Google Таблицу.")
        df = pd.read_csv(sheet_url_to_csv(sheet_url))
    elif source_type == "Файл с компьютера":
        if not file_obj:
            raise ValueError("Загрузите файл с базой клиентов (.xlsx, .csv или .txt).")
        df = read_clients_file(file_obj)
    elif source_type == "Ввести вручную":
        if manual_df is None or len(manual_df) == 0:
            raise ValueError("Заполните таблицу клиентов вручную.")
        df = manual_df.copy()
    else:
        raise ValueError("Неизвестный источник базы клиентов.")

    df.columns = [str(c).strip() for c in df.columns]
    if "Имя клиента" in df.columns:
        df = df[df["Имя клиента"].astype(str).str.strip() != ""]

    if "Имя клиента" not in df.columns or "Скидка" not in df.columns:
        raise ValueError("В базе клиентов должны быть колонки «Имя клиента» и «Скидка».")
    return df


def get_crm_discount(client_name: str, df: pd.DataFrame) -> str:
    row = df[
        df["Имя клиента"].astype(str).str.strip().str.lower() == client_name.strip().lower()
    ]
    if row.empty:
        raise ValueError(
            f"Клиент '{client_name}' не найден в базе. Проверьте написание имени."
        )
    return str(row.iloc[0]["Скидка"]).replace("%", "").strip()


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


def check_vk(source_type, sheet_url, base_file, manual_table, client_name, vk_token):
    if not vk_token:
        return "Ошибка: введите токен сообщества ВК."
    if not client_name:
        return "Ошибка: укажите имя клиента."
    try:
        df = load_clients_df(source_type, sheet_url, base_file, manual_table)
        crm_discount = get_crm_discount(client_name, df)

        vk_session = vk_api.VkApi(token=vk_token.strip())
        vk = vk_session.get_api()
        conversations = vk.messages.getConversations(count=1)["items"]
        if not conversations:
            return "В сообществе нет ни одного сообщения."
        last_msg = conversations[0]["last_message"]
        text = last_msg.get("text", "").strip()
        if not text:
            return "Последнее сообщение пустое (возможно, это вложение). Напишите текстовое сообщение в сообщество."
        return build_report(text, client_name.strip(), crm_discount)
    except Exception as e:
        return f"Ошибка: {e}"


def check_document(source_type, sheet_url, base_file, manual_table, client_name, doc_file):
    if not doc_file:
        return "Ошибка: загрузите документ для проверки."
    if not client_name:
        return "Ошибка: укажите имя клиента."
    try:
        df = load_clients_df(source_type, sheet_url, base_file, manual_table)
        crm_discount = get_crm_discount(client_name, df)

        text = extract_text_from_file(doc_file)
        if not text.strip():
            return "Не удалось извлечь текст из документа."
        return build_report(text, client_name.strip(), crm_discount)
    except Exception as e:
        return f"Ошибка: {e}"


with gr.Blocks(title="AI-Аудитор обещаний") as iface:
    gr.Markdown("# 🕵️‍♂️ AI-Аудитор обещаний")
    gr.Markdown(
        "Сервис сверяет обещания менеджеров с вашей базой клиентов "
        "и показывает расхождения руководителю."
    )

    gr.Markdown("## 📊 База клиентов")
    gr.Markdown(
        "Выберите, откуда программа берёт данные клиентов. "
        "В любом источнике нужны колонки **«Имя клиента»** и **«Скидка»** "
        "(третья колонка «Срок» — необязательна)."
    )
    source_type = gr.Radio(
        choices=["Google Таблица", "Файл с компьютера", "Ввести вручную"],
        value="Google Таблица",
        label="Источник базы клиентов",
    )
    with gr.Column(visible=True) as google_group:
        sheet_url = gr.Textbox(
            label="Ссылка на Google Таблицу",
            placeholder="https://docs.google.com/spreadsheets/d/.../edit",
        )
    with gr.Column(visible=False) as file_group:
        base_file = gr.File(
            label="Файл с базой клиентов (.xlsx, .csv, .txt)",
            file_types=[".xlsx", ".csv", ".txt"],
            type="filepath",
        )
    with gr.Column(visible=False) as manual_group:
        manual_table = gr.Dataframe(
            headers=["Имя клиента", "Скидка", "Срок"],
            value=[["ООО Ромашка", "10", ""], ["Иван Иванов", "5", ""]],
            datatype=["str", "str", "str"],
            type="pandas",
            label="Таблица клиентов (можно редактировать)",
            interactive=True,
        )
    client_name = gr.Textbox(
        label="Имя клиента (как в базе)",
        placeholder="ООО Ромашка",
    )

    def update_source_visibility(source):
        return (
            gr.update(visible=source == "Google Таблица"),
            gr.update(visible=source == "Файл с компьютера"),
            gr.update(visible=source == "Ввести вручную"),
        )

    source_type.change(
        fn=update_source_visibility,
        inputs=source_type,
        outputs=[google_group, file_group, manual_group],
    )

    with gr.Tab("🎬 Демо-режим"):
        gr.Markdown(
            "**В демо-режиме ничего заполнять не нужно.** Нажмите кнопку — программа покажет "
            "пример отчёта о нарушении."
        )
        demo_btn = gr.Button("Показать пример проверки", variant="primary")
        demo_output = gr.Textbox(label="Пример отчёта", lines=8)
        demo_btn.click(fn=run_demo, inputs=[], outputs=demo_output)

    with gr.Tab("🔌 Проверить ВКонтакте"):
        gr.Markdown(
            "Введите токен сообщества ВК и нажмите кнопку. "
            "**Токен ВК — это ключ доступа сообщества, а не пароль от личной страницы.** "
            "Создаётся в управлении сообществом: Работа с API → Создать ключ."
        )
        vk_token = gr.Textbox(label="Токен сообщества ВК (скрыт)", type="password")
        check_btn = gr.Button("Проверить новые сообщения", variant="primary")
        audit_output = gr.Textbox(label="Отчёт для руководителя", lines=8)
        check_btn.click(
            fn=check_vk,
            inputs=[source_type, sheet_url, base_file, manual_table, client_name, vk_token],
            outputs=audit_output,
        )

    with gr.Tab("📄 Проверить документ"):
        gr.Markdown(
            "Загрузите документ с компьютера (`.txt`, `.docx`, `.pdf` или `.xlsx`) — "
            "программа извлечёт текст и проверит обещания так же, как для сообщения из ВК."
        )
        doc_file = gr.File(
            label="Документ для проверки",
            file_types=[".txt", ".docx", ".pdf", ".xlsx"],
            type="filepath",
        )
        check_doc_btn = gr.Button("Проверить документ", variant="primary")
        doc_output = gr.Textbox(label="Отчёт для руководителя", lines=8)
        check_doc_btn.click(
            fn=check_document,
            inputs=[source_type, sheet_url, base_file, manual_table, client_name, doc_file],
            outputs=doc_output,
        )

if __name__ == "__main__":
    iface.launch(inbrowser=True)