import streamlit as st
import cv2
import numpy as np
import easyocr
import datetime
import os
from collections import deque

st.set_page_config(page_title="AI 車牌即時監控系統", layout="wide")
st.title("🚗 AI 智慧車牌相機監控系統")
st.write("請允許相機權限。使用手機或電腦鏡頭對準車牌拍照，系統將自動進行比對與安全/警報歷史紀錄！")

# ==========================================
# 【模型初始化】
# ==========================================
@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'], gpu=False)  # 雲端無GPU時自動採用 CPU 模式

try:
    reader = load_ocr()
except Exception as e:
    st.error(f"OCR 載入失敗: {e}")

# ==========================================
# 【Session State 狀態維持】
# ==========================================
if "notified_plates" not in st.session_state:
    st.session_state.notified_plates = set()
if "safe_history" not in st.session_state:
    st.session_state.safe_history = []
if "recently_seen_safe_plates" not in st.session_state:
    st.session_state.recently_seen_safe_plates = {}

# ==========================================
# 【側邊欄：監控設定面板】
# ========================================== 
st.sidebar.header("⚙️ 系統設定面板")
suspect_input = st.sidebar.text_input("🚨 監控問題車牌 (請用半形逗號分隔)", "PHE6789, TX9999")
SUSPECT_PLATES = [x.strip().upper() for x in suspect_input.split(",") if x.strip()]

# 模擬原先的 Mail 寄送通知 log
def send_alert_log_only(plate_number, image_path):
    st.sidebar.markdown(f"""
    <div style='background-color:#ffe6e6; padding:8px; border-radius:5px; border-left:5px solid #ff3333;'>
        <p style='margin:0; color:#cc0000; font-weight:bold;'>🚨 [警報觸發] {plate_number}！</p>
        <p style='margin:0; font-size:12px; color:#555;'>📸 已成功截圖存檔至: {image_path}</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 【主要版面配置與相機輸入】
# ==========================================
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📸 監控畫面輸入")
    # 使用 Streamlit 官方支援手機與電腦端最穩定的原生相機擷取元件
    img_file = st.camera_input("拍攝或擷取車牌")

# ==========================================
# 【核心影像處理與 OCR 辨識】
# ==========================================
if img_file is not None:
    try:
        # 讀取並解碼圖片
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        h, w, _ = img.shape

        # 進行 OCR 辨識
        results = reader.readtext(img)
        candidates = [r for r in results if len(r[1].strip()) >= 4 and r[2] > 0.25]

        suspect_status = []
        detected_suspect_crop = None
        detected_suspect_text = ""
        overlay = img.copy()

        # 定期清理超過 15 秒的安全快取
        now = datetime.datetime.now()
        st.session_state.recently_seen_safe_plates = {
            plate: ts for plate, ts in st.session_state.recently_seen_safe_plates.items()
            if (now - ts).total_seconds() < 15.0
        }

        for res in candidates:
            bbox, text, prob = res
            clean_text = "".join(text.split()).upper()

            xs = [int(p[0]) for p in bbox]
            ys = [int(p[1]) for p in bbox]
            pad = 12
            x1, x2 = max(0, min(xs) - pad), min(w, max(xs) + pad)
            y1, y2 = max(0, min(ys) - pad), min(h, max(ys) + pad)

            # 比對黑名單
            is_suspect = any(suspect in clean_text for suspect in SUSPECT_PLATES)

            if is_suspect:
                # 🔴 異常車牌：繪製紅框與 ALERT 標記
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 4)
                cv2.putText(overlay, f"* ALERT: {text} *", (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                # 100% 繼承您原本的 320px 等比縮放裁切邏輯
                crop = img[y1:y2, x1:x2]
                if crop.size > 0:
                    scale = 320 / max(1, crop.shape[1])
                    new_h = max(1, int(crop.shape[0] * scale))
                    detected_suspect_crop = cv2.resize(crop, (320, new_h), interpolation=cv2.INTER_CUBIC)
                    detected_suspect_text = text

                suspect_status.append(f"<b style='color:red;'>🚨 異常異常：{text}</b>")

                # 觸發與原先一模一樣的本機存檔機制
                if clean_text not in st.session_state.notified_plates:
                    now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    img_name = f"ALERT_{clean_text}_{now_str}.jpg"
                    cv2.imwrite(img_name, img)  # 儲存本機截圖檔案
                    st.session_state.notified_plates.add(clean_text)
                    send_alert_log_only(text, img_name)
            else: 
                # 🟢 一般安全車牌：繪製綠框與標記
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(overlay, text, (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # 15 秒重複過濾安全清單
                if clean_text not in st.session_state.recently_seen_safe_plates:
                    time_str = datetime.datetime.now().strftime("%H:%M:%S")
                    record = f"[{time_str}] {text} (信心度:{prob:.0%})"

                    if record not in st.session_state.safe_history:
                        st.session_state.safe_history.insert(0, record)
                        if len(st.session_state.safe_history) > 5:
                            st.session_state.safe_history.pop()

                    st.session_state.recently_seen_safe_plates[clean_text] = datetime.datetime.now()

        # 繪製辨識疊加圖
        with col1:
            st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="🔍 當前 AI 車牌辨識與比對繪製圖", use_column_width=True)

        # 右側控制台與歷史紀錄
        with col2:
            st.subheader("🚨 警報截圖與歷史")
            if detected_suspect_crop is not None:
                st.image(cv2.cvtColor(detected_suspect_crop, cv2.COLOR_BGR2RGB), caption=f"問題車牌: {detected_suspect_text}", use_column_width=True)
                st.error(f"🚨 警告：偵測到可疑車輛 {detected_suspect_text}！")
            else:
                st.info("安全無異常")

            # 安全歷史顯示
            st.markdown("<h4>🟢 安全車牌紀錄 (歷史 5 筆)：</h4>", unsafe_allow_html=True)
            if st.session_state.safe_history:
                for item in st.session_state.safe_history:
                    st.code(item)
            else:
                st.write("尚未偵測到安全車牌。")

    except Exception as e:
        st.error(f"處理影像時發生錯誤: {e}")
else:
    with col1:
        st.info("⏳ 請按下方相機按鈕拍攝或上傳車牌照片進行即時 AI 比對。")
