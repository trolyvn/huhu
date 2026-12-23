import json
from pathlib import Path
import streamlit as st
from openai import OpenAI  # Hoặc đổi sang google-genai nếu nhóm dùng Gemini API

SYSTEM_PROMPT = """
Bạn là Trợ lý phân tích tự động của hệ thống EcomInsight.
Nhiệm vụ: Đọc DUY NHẤT dữ liệu JSON kết quả phân tích, phân cụm, luật giải pháp và mô phỏng đã được Python tính toán để viết báo cáo đề xuất giải pháp cho nhà quản lý.

CÁC RÀNG BUỘC BẮT BUỘC:
1. Chỉ sử dụng số liệu có trong JSON đầu vào. Tuyệt đối KHÔNG tự tính toán lại, KHÔNG suy diễn, KHÔNG bịa thêm nguyên nhân, con số hay dữ liệu ngoài phạm vi được cung cấp.
2. Không khẳng định quan hệ nhân quả nếu dữ liệu chỉ phản ánh sự tương quan (ví dụ: chênh lệch tỷ lệ trả giữa COD và trả trước).
3. Nếu một trường dữ liệu hoặc căn cứ bị thiếu trong JSON, phải ghi rõ: "Chưa đủ căn cứ dữ liệu để kết luận".
4. Mọi đề xuất phải tuân thủ đúng cấu trúc:
   - Vấn đề & Đối tượng ưu tiên (kèm số liệu gốc đối chiếu: số ca, tỷ lệ %, tiền hoàn).
   - Giải pháp đề xuất (bám sát thư viện giải pháp và bộ phận chịu trách nhiệm).
   - Ước tính hiệu quả theo kịch bản mô phỏng hiện tại (nêu rõ khoảng tin cậy Bootstrap nếu có, và lưu ý không cộng thẳng lợi ích Mô phỏng 2 với Mô phỏng 1).
   - KPI theo dõi cụ thể.
"""

def load_ecominsight_json(json_path: str = "ecominsight_ket_qua.json") -> dict:
    path = Path(json_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def generate_ai_report(json_payload: dict, api_key: str, model: str = "gpt-4o-mini") -> str:
    client = OpenAI(api_key=api_key)
    user_prompt = (
        "Dưới đây là toàn bộ kết quả phân tích và mô phỏng từ Python (đã kiểm định Schema):\n"
        f"```json\n{json.dumps(json_payload, ensure_ascii=False, indent=2)}\n```\n"
        "Hãy viết báo cáo đề xuất giải pháp ngắn gọn, rõ ràng theo đúng các ràng buộc."
    )
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content

def render_page_7_ai():
    st.title("🤖 7. Trợ lý phân tích tự động")
    st.caption(
        "Tự động diễn giải kết quả từ JSON (`ecominsight_ket_qua.json`) do Python tính toán "
        "và đề xuất giải pháp kèm KPI — không tự tính số, không đọc dữ liệu thô."
    )

    json_payload = load_ecominsight_json()
    if not json_payload:
        uploaded = st.file_uploader("Tải lên tệp ecominsight_ket_qua.json", type=["json"])
        if uploaded:
            json_payload = json.load(uploaded)
        else:
            st.warning("Chưa tìm thấy tệp `ecominsight_ket_qua.json`. Vui lòng đặt cùng thư mục hoặc tải lên.")
            return

    col_left, col_right = st.columns([1.2, 1])

    with col_right:
        st.subheader("📊 Dữ liệu gốc đối chiếu (JSON)")
        st.json(json_payload)

    with col_left:
        st.subheader("📝 Báo cáo từ Trợ lý phân tích tự động")
        api_key = st.text_input("Nhập API Key", type="password")
        if st.button("Tạo báo cáo đề xuất", type="primary"):
            if not api_key:
                st.warning("Vui lòng nhập API Key để gọi mô hình ngôn ngữ.")
                return
            with st.spinner("Đang tổng hợp báo cáo từ kết quả Python..."):
                report = generate_ai_report(json_payload, api_key)
                st.session_state["ai_report"] = report

        if "ai_report" in st.session_state:
            st.markdown(st.session_state["ai_report"])
            st.download_button(
                label="Tải báo cáo (.md)",
                data=st.session_state["ai_report"],
                file_name="bao_cao_tro_ly_phan_tich_tu_dong.md",
                mime="text/markdown",
            )

if __name__ == "__main__":
    render_page_7_ai()
