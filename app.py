import json
import re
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

def check_vk(vk_token, client_name, sheet_url):
    if not vk_token or not client_name or not sheet_url:
        return "Ошибка: заполните все поля (токен ВК, имя клиента, ссылку на таблицу)."

    try:
        # 1. Подключаемся к ВК и берем последнее сообщение сообщества
        vk_session = vk_api.VkApi(token=vk_token.strip())
        vk = vk_session.get_api()
        conversations = vk.messages.getConversations(count=1)['items']

        if not conversations:
            return "В сообществе нет ни одного сообщения."

        last_msg = conversations[0]['last_message']
        text = last_msg['text']

        # 2. Читаем таблицу CRM по ссылке
        csv_url = sheet_url.strip()
        if "/edit" in csv_url:
            csv_url = csv_url.split("/edit")[0] + "/export?format=csv"

        df = pd.read_csv(csv_url)
        client_row = df[df['Имя клиента'].astype(str).str.lower() == client_name.strip().lower()]

        if client_row.empty:
            return f"Клиент '{client_name}' не найден в таблице CRM."

        crm_discount = str(client_row.iloc[0]['Скидка']).strip()

        # 3. Просим нейросеть вытащить обещания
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
        raw_result = output[0]['generated_text'][-1]['content']

        json_match = re.search(r'\{.*\}', raw_result, re.DOTALL)
        clean_json_str = json_match.group(0) if json_match else raw_result
        promises = json.loads(clean_json_str)

        # 4. Формируем отчет
        lines = [
            f"📩 Последнее сообщение из ВК: {text}",
            f"📊 Скидка в CRM для {client_name}: {crm_discount}%",
            "",
            "--- РЕЗУЛЬТАТ АУДИТА ---"
        ]

        alerts = []
        if promises.get("скидка") and crm_discount not in str(promises.get("скидка")):
            alerts.append(
                f"🚨 ВНИМАНИЕ! В ВК пообещали скидку {promises.get('скидка')}, "
                f"а в CRM указано {crm_discount}%"
            )
        if promises.get("срок") and promises.get("срок") != "null":
            alerts.append(
                f"🚨 ВНИМАНИЕ! Пообещали срок {promises.get('срок')}, "
                "но в CRM его нет!"
            )

        if alerts:
            lines.extend(alerts)
        else:
            lines.append("✅ Расхождений не найдено.")

        return "\n".join(lines)

    except Exception as e:
        return f"Ошибка: {e}"

# Создаем окно программы
iface = gr.Interface(
    fn=check_vk,
    inputs=[
        gr.Textbox(label="Токен ВК (скрыт)", type="password"),
        gr.Textbox(label="Имя клиента (как в таблице)", placeholder="ООО Ромашка"),
        gr.Textbox(
            label="Ссылка на Google Таблицу",
            placeholder="https://docs.google.com/spreadsheets/d/.../edit"
        ),
    ],
    outputs=gr.Textbox(label="Отчет для руководителя", lines=8),
    title="🕵️‍♂️ AI-Аудитор обещаний (Проверка по кнопке)",
    description="Вставьте токен, имя клиента и ссылку на таблицу, затем нажмите «Проверить»."
)

if __name__ == "__main__":
    # Запускаем локальный сайт и открываем его в браузере по умолчанию
    iface.launch(inbrowser=True)
