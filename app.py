import streamlit as st
import cv2
import numpy as np
import easyocr
import pandas as pd
import datetime
import base64
import streamlit.components.v1 as components

st.set_page_config(page_title="AI 車牌即時監控系統", layout="wide")
st.title("🚗 AI 智慧車牌免點擊即時自動監控系統")
st.write("系統會自動啟動您的相機，不需手動按拍照，即可連續、即時偵測車牌。")

# 2. 初始化 OCR 讀取器 (CPU 模式)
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

# 5. 主網頁排版 (左側：即時視訊串流，右側：辨識結果狀態)
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📸 手機/電腦鏡頭即時串流")
    
    # 使用 HTML5 / JavaScript 在前端實現無需點按的即時影像回傳迴圈
    webcams_html = """
    <div style="position: relative; width: 100%; max-width: 480px;">
        <video id="video" width="480" height="360" autoplay playsinline style="border: 2px solid #333; display: block;"></video>
        <canvas id="canvas" width="480" height="360" style="display:none;"></canvas>
    </div>
    <script>
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const context = canvas.getContext('2d');

        // 優先請求手機後置鏡頭 (facingMode: environment)
        navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'environment', width: 480, height: 360 }
        })
        .then((stream) => {
            video.srcObject = stream;
            video.play();
        })
        .catch((err) => {
            // 若手機不支援或無後鏡頭，改使用預設相機
            navigator.mediaDevices.getUserMedia({ video: true })
            .then((stream) => {
                video.srcObject = stream;
                video.play();
            });
        });

        // 連續不斷自動將影像轉成 Base64 回傳給 Streamlit
        function captureFrame() {
            context.drawImage(video, 0, 0, 480, 360);
            const dataURL = canvas.toDataURL('image/jpeg', 0.7);
            // 透過 Streamlit 的視窗通訊將影像拋送回去
            window.parent.postMessage({type: 'streamlit:setComponentValue', value: dataURL}, '*');
        }
        
        // 每 1.2 秒自動抓拍一張進行辨識，既即時又不會過度佔用 CPU
        setInterval(captureFrame, 1200);
    </script>
    """
    
    # 渲染 JS 連續視訊元件，並接收當前 Base64 畫面
    img_base64_data = components.html(webcams_html, height=400)

# 6. 當接收到即時畫面時的 Python OCR 處理邏輯
if img_base64_data:
    try:
        # 解碼前端傳過來的 Base64 圖片
        header, encoded = img_base64_data.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        np_img = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
        h, w, _ = img.shape

        # 進行 OCR 車牌辨識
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

        with col1:
            st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="當前即時辨識疊加圖")

        with col2:
            st.subheader("🚨 警報截圖與歷史")
            if detected_suspect_crop is not None:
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
    except Exception as e:
        pass
