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

# 初始化 OCR 讀取器
@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'], gpu=False)

try:
    reader = load_ocr()
except Exception as e:
    st.error(f"OCR 初始化失敗: {e}")

# 建立 Session State 快取
if "notified_plates" not in st.session_state:
    st.session_state.notified_plates = set()
if "safe_history" not in st.session_state:
    st.session_state.safe_history = []

# 側邊欄設定
try:
    st.sidebar.header("⚙️ 系統設定面板")
    suspect_input = st.sidebar.text_input("🚨 監控問題車牌 (請用逗號分隔)", "PHE6789, TX9999")
    SUSPECT_PLATES = [x.strip().upper() for x in suspect_input.split(",") if x.strip()]
except:
    SUSPECT_PLATES = []

# 主網頁排版
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📸 手機/電腦鏡頭即時串流")
    
    # 手機全響應式 RWD 視訊元件
    webcams_html = """
    <div style="position: relative; width: 100%; max-width: 640px; margin: 0 auto;">
        <video id="video" width="100%" height="auto" autoplay playsinline style="border: 2px solid #333; display: block; border-radius: 8px; background-color: #000;"></video>
        <canvas id="canvas" width="640" height="480" style="display:none;"></canvas>
    </div>
    <script>
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const context = canvas.getContext('2d');

        // 精準尋找後鏡頭
        const constraints = {
            video: { 
                facingMode: { ideal: 'environment' },
                width: { ideal: 640 },
                height: { ideal: 480 }
            }
        };

        navigator.mediaDevices.getUserMedia(constraints)
        .then((stream) => {
            video.srcObject = stream;
            video.play();
        })
        .catch((err) => {
            // 備用方案：一般相機
            navigator.mediaDevices.getUserMedia({ video: true })
            .then((stream) => {
                video.srcObject = stream;
                video.play();
            });
        });

        function captureFrame() {
            if (video.readyState === video.HAVE_ENOUGH_DATA) {
                // 確保寬高符合比例寫入 Canvas 避免失真
                context.drawImage(video, 0, 0, 640, 480);
                const dataURL = canvas.toDataURL('image/jpeg', 0.6);
                window.parent.postMessage({type: 'streamlit:setComponentValue', value: dataURL}, '*');
            }
        }
        
        // 每 1.2 秒自動抓一幀，提升手機辨識靈敏度
        setInterval(captureFrame, 1200);
    </script>
    """
    
    # 加高 iframe 高度，防止在手機端被截斷
    img_base64_data = components.html(webcams_html, height=450)

# Python 影像解析與辨識邏輯
if img_base64_data and isinstance(img_base64_data, str) and img_base64_data.startswith("data:image"):
    try:
        # 清洗 Base64 標頭
        if "," in img_base64_data:
            encoded = img_base64_data.split(",")[1]
        else:
            encoded = img_base64_data
            
        img_bytes = base64.b64decode(encoded)
        np_img = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
        
        if img is not None:
            h, w, _ = img.shape
            
            # OCR 影像車牌辨識
            results = reader.readtext(img)
            candidates = [r for r in results if len(r[1].strip()) >= 4 and r[2] > 0.22] # 稍微調降門檻至 22%

            detected_suspect_crop = None
            detected_suspect_text = ""
            overlay = img.copy()

            for res in candidates:
                bbox, text, prob = res
                clean_text = "".join(text.split()).upper()

                xs = [int(p[0]) for p in bbox]
                ys = [int(p[1]) for p in bbox]
                pad = 10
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
                    
                    # 防止連續幀洗版
                    is_duplicate = False
                    if st.session_state.safe_history:
                        last_record = st.session_state.safe_history[0]
                        if text in last_record:
                            is_duplicate = True
                            
                    if not is_duplicate:
                        st.session_state.safe_history.insert(0, record)
                        if len(st.session_state.safe_history) > 5:
                            st.session_state.safe_history.pop()

            with col1:
                st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="🔍 即時 AI 畫格辨識疊加圖", use_column_width=True)

            with col2:
                st.subheader("🚨 警報截圖與歷史")
                if detected_suspect_crop is not None:
                    st.image(cv2.cvtColor(detected_suspect_crop, cv2.COLOR_BGR2RGB), caption=f"問題車牌: {detected_suspect_text}", use_column_width=True)
                    st.error(f"🚨 警告：偵測到可疑車輛 {detected_suspect_text}！")
                else:
                    st.info("安全無異常")

                st.write("🟢 安全車牌紀錄 (歷史 5 筆)")
                if st.session_state.safe_history:
                    for item in st.session_state.safe_history:
                        st.code(item)
                else:
                    st.write("尚未偵測到安全車牌。請將鏡頭對準車牌。")
        else:
            st.warning("⚠️ 手機影像解碼失敗，正在重試中...")
    except Exception as e:
        st.error(f"⚠️ 處理即時畫面時發生錯誤: {e}")
else:
    with col1:
        st.info("⏳ 正在啟動手機相機串流，請確保已允許相機存取權限...")
