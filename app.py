import streamlit as st
import cv2
import numpy as np
import easyocr
import pandas as pd
import datetime
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

# 1. 網頁基本設定
st.set_page_config(page_title="AI 車牌與異常車輛監控系統", layout="wide")
st.title("🚗 AI 智慧車牌辨識與可疑車輛監控網頁版")
st.write("請允許瀏覽器使用您的相機，拍攝或對準車牌即可自動進行即時比對。")

# 2. 初始化 OCR 讀取器 (使用快取避免重覆載入)
@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'], gpu=False)

reader = load_ocr()

# 3. 建立 Session State 快取
if "notified_plates" not in st.session_state:
    st.session_state.notified_plates = set()
if "safe_history" not in st.session_state:
    st.session_state.safe_history = []

# 4. 側邊欄設定
st.sidebar.header("⚙️ 系統設定面板")
suspect_input = st.sidebar.text_input("🚨 監控問題車牌 (請用逗號分隔)", "PHE6789, TX9999")
SUSPECT_PLATES = [x.strip().upper() for x in suspect_input.split(",") if x.strip()]

# 發信設定
st.sidebar.subheader("📧 郵件警報通知")
send_email_active = st.sidebar.checkbox("啟用郵件警報功能", value=False)
sender_email = st.sidebar.text_input("寄件者 Gmail", "your_email@gmail.com")
sender_password = st.sidebar.text_input("Gmail 應用程式密碼", type="password")
receiver_email = st.sidebar.text_input("收件者 Email", "your_email@gmail.com")

def send_alert_email(plate_number, img_bytes):
    try:
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = receiver_email
        msg['Subject'] = f"【系統警報】偵測到異常車牌：{plate_number}"
        
        body = f"系統於 {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} 偵測到可疑車輛。\n車牌號碼：{plate_number}"
        msg.attach(MIMEText(body, 'plain'))
        
        image = MIMEImage(img_bytes, name=f"ALERT_{plate_number}.jpg")
        msg.attach(image)
        
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(sender_email, sender_password)
            server.sendmail(sender_email, receiver_email, msg.as_string())
        return True
    except Exception as e:
        st.sidebar.error(f"郵件寄送失敗: {e}")
        return False

# 5. 主網頁排版
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📸 即時監控畫面")
    img_file = st.camera_input("拍攝車牌")

if img_file is not None:
    file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    h, w, _ = img.shape
    
    results = reader.readtext(img)
    candidates = [r for r in results if len(r[1].strip()) >= 4 and r[2] > 0.25]
    
    detected_suspect_crop = None
    detected_suspect_text = ""
    
    overlay = img.copy()
    
    for res in candidates:
        bbox, text, prob = res
        clean_text = "".join(text.split()).upper()
        
        xs = [int(p[0]) for p in bbox]
        ys = [int(p[1]) for p in bbox]
        pad = 12
        x1, x2 = max(0, min(xs) - pad), min(w, max(xs) + pad)
        y1, y2 = max(0, min(ys) - pad), min(h, max(ys) + pad)
        
        is_suspect = any(suspect in clean_text for suspect in SUSPECT_PLATES)
        
        if is_suspect:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cv2.putText(overlay, f"* ALERT: {text} *", (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            detected_suspect_crop = img[y1:y2, x1:x2]
            detected_suspect_text = text
            
            if send_email_active and clean_text not in st.session_state.notified_plates:
                _, img_encoded = cv2.imencode('.jpg', img)
                success = send_alert_email(text, img_encoded.tobytes())
                if success:
                    st.session_state.notified_plates.add(clean_text)
        else: 
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(overlay, text, (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            time_str = datetime.datetime.now().strftime("%H:%M:%S")
            record = f"[{time_str}] {text} (信心度:{prob:.0%})"
            if record not in st.session_state.safe_history:
                st.session_state.safe_history.insert(0, record)
                if len(st.session_state.safe_history) > 5:
                    st.session_state.safe_history.pop()

    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="辨識結果")

with col2:
    st.subheader("🚨 警報截圖與歷史")
    if 'detected_suspect_crop' in locals() and detected_suspect_crop is not None:
        st.image(cv2.cvtColor(detected_suspect_crop, cv2.COLOR_BGR2RGB), caption=f"問題車牌: {detected_suspect_text}")
        st.error(f"🚨 警告：偵測到可疑車輛 {detected_suspect_text}！")
    else:
        st.info("安全無異常")
        
    st.write("🟢 安全車牌紀錄 (歷史 5 筆)")
    if st.session_state.safe_history:
        for item in st.session_state.safe_history:
            st.code(item)
    else:
        st.write("無紀錄")
