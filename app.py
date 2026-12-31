import streamlit as st
import cv2
import numpy as np
import easyocr
import pandas as pd
import datetime

st.set_page_config(page_title="AI 車牌智慧監控系統", layout="wide")
st.title("🚗 AI 智慧車牌相機監控系統")
st.write("使用說明：請允許相機權限。在手機上會自動啟用後置鏡頭，對準車牌拍照後系統會立刻自動解析！")

# 1. 載入 OCR 辨識引擎
@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'], gpu=False)

try:
    reader = load_ocr()
except Exception as e:
    st.error(f"OCR 載入失敗: {e}")

# 2. 建立 Session State
if "safe_history" not in st.session_state:
    st.session_state.safe_history = []

# 3. 側邊欄設定
st.sidebar.header("⚙️ 系統監控設定")
suspect_input = st.sidebar.text_input("🚨 監控問題車牌 (請用半形逗號分隔)", "PHE6789, TX9999")
SUSPECT_PLATES = [x.strip().upper() for x in suspect_input.split(",") if x.strip()]

# 4. 版面配置
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📸 車牌相機鏡頭")
    # 使用 Streamlit 官方標準相機輸入元件，安全無跨網域通訊阻擋問題
    img_file = st.camera_input("請將鏡頭對準車牌")

if img_file is not None:
    try:
        # 轉為 OpenCV 格式圖片
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is not None:
            h, w, _ = img.shape
            
            # OCR 辨識
            with st.spinner("AI 正在解析車牌中..."):
                results = reader.readtext(img)
            
            # 篩選車牌文字 (長度大於等於4、信心度大於 20%)
            candidates = [r for r in results if len(r[1].strip()) >= 4 and r[2] > 0.20]

            detected_suspect_crop = None
            detected_suspect_text = ""
            overlay = img.copy()

            for res in candidates:
                bbox, text, prob = res
                clean_text = "".join(text.split()).upper()

                # 取得框線位置並加上保護邊距
                xs = [int(p[0]) for p in bbox]
                ys = [int(p[1]) for p in bbox]
                pad = 15
                x1, x2 = max(0, min(xs) - pad), min(w, max(xs) + pad)
                y1, y2 = max(0, min(ys) - pad), min(h, max(ys) + pad)

                is_suspect = any(suspect in clean_text for suspect in SUSPECT_PLATES)

                if is_suspect:
                    # 繪製警報紅框
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 4)
                    cv2.putText(overlay, f"* ALERT: {text} *", (x1, max(35, y1 - 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                    detected_suspect_crop = img[y1:y2, x1:x2]
                    detected_suspect_text = text
                else: 
                    # 一般綠框
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(overlay, text, (x1, max(35, y1 - 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                    time_str = datetime.datetime.now().strftime("%H:%M:%S")
                    record = f"[{time_str}] {text} (信心度:{prob:.0%})"

                    if record not in st.session_state.safe_history:
                        st.session_state.safe_history.insert(0, record)
                        if len(st.session_state.safe_history) > 5:
                            st.session_state.safe_history.pop()

            # 呈現辨識疊加圖
            with col1:
                st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="🔍 AI 車牌辨識完成圖", use_column_width=True)

            # 右側警報顯示與紀錄區
            with col2:
                st.subheader("🚨 監控警報結果")
                if detected_suspect_crop is not None:
                    st.image(cv2.cvtColor(detected_suspect_crop, cv2.COLOR_BGR2RGB), caption=f"偵測到問題車牌: {detected_suspect_text}", use_column_width=True)
                    st.error(f"🚨 警告：偵測到可疑車輛 {detected_suspect_text}！")
                else:
                    st.success("🟢 目前安全無異常")

                st.write("📋 最近辨識成功紀錄")
                if st.session_state.safe_history:
                    for item in st.session_state.safe_history:
                        st.code(item)
                else:
                    st.write("尚未有辨識數據")
        else:
            st.error("❌ 圖片解碼失敗，請重試。")
    except Exception as e:
        st.error(f"⚠️ 辨識過程發生錯誤: {e}")
