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
st.write("系統已啟動相機，每 1.5 秒自動截圖辨識，無需手動點按拍照！")

# 1. 載入 OCR 辨識引擎 (快取)
@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'], gpu=False)

try:
    reader = load_ocr()
except Exception as e:
    st.error(f"OCR 初始化失敗: {e}")

# 2. 初始化 Session State 變數
if "safe_history" not in st.session_state:
    st.session_state.safe_history = []

# 3. 側邊欄設定
st.sidebar.header("⚙️ 系統設定面板")
suspect_input = st.sidebar.text_input("🚨 監控問題車牌 (請用半形逗號分隔)", "PHE6789, TX9999")
SUSPECT_PLATES = [x.strip().upper() for x in suspect_input.split(",") if x.strip()]

# 4. 版面配置
col1, col2 = st.columns([2, 1])

# 利用 Streamlit 內建 text_input 接收 JS 回傳的數據，此方法完全避開 iframe 跨網域沙盒封鎖問題
# 使用 CSS 稍微縮小外觀以保持簡潔，並放在最顯眼位置作為資料對接點
img_base64_data = st.text_input("📷 數據同步傳輸通道 (請勿修改此欄位內容)", value="", key="raw_img_data")

with col1:
    st.subheader("📸 即時監控鏡頭")

    # HTML5 鏡頭與數據穿透機制
    js_camera_html = """<div style='position: relative; width: 100%; max-width: 640px; margin: 0 auto;'>
    <video id='video' width='100%' height='auto' autoplay playsinline style='border: 2px solid #333; border-radius: 8px; background-color: #000;'></video>
    <canvas id='canvas' width='640' height='480' style='display:none;'></canvas>
</div>
<script>
    const video = document.getElementById('video');
    const canvas = document.getElementById('canvas');
    const context = canvas.getContext('2d');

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
        navigator.mediaDevices.getUserMedia({ video: true })
        .then((stream) => {
            video.srcObject = stream;
            video.play();
        });
    });

    function sendFrame() {
        if (video.readyState === video.HAVE_ENOUGH_DATA) {
            context.drawImage(video, 0, 0, 640, 480);
            const dataURL = canvas.toDataURL('image/jpeg', 0.5);

            // 尋找父級 Streamlit 頁面中對應的 text_input 元素，強行注入資料並觸發 React 更新事件
            // 這種雙向注入在 Streamlit 雲端中極為穩定，能徹底穿透 iframe 沙盒
            const textInputs = window.parent.document.querySelectorAll('input[type="text"]');
            let targetInput = null;
            for (let input of textInputs) {
                if (input.parentElement && input.parentElement.innerHTML.includes('raw_img_data')) {
                    targetInput = input;
                    break;
                }
            }
            if (!targetInput && textInputs.length > 0) {
                targetInput = textInputs[0];
            }

            if (targetInput) {
                // 使用 React 特有的事件派發器，確保 Streamlit 後端能偵測到數值的即時變更
                const lastValue = targetInput.value;
                targetInput.value = dataURL;
                const event = new Event('input', { bubbles: true });
                const tracker = targetInput._valueTracker;
                if (tracker) {
                    tracker.setValue(lastValue);
                }
                targetInput.dispatchEvent(event);
            }
        }
    }
    // 每 1.5 秒自動拍攝一張回傳
    setInterval(sendFrame, 1500);
</script>"""

    # 使用 Streamlit 官方 html 渲染前端相機串流與 JS 邏輯
    components.html(js_camera_html, height=450)

# 5. 核心 OCR 辨識邏輯
if img_base64_data and isinstance(img_base64_data, str) and img_base64_data.startswith("data:image"):
    try:
        # 解碼 Base64 數據
        header, encoded = img_base64_data.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        np_img = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        if img is not None:
            h, w, _ = img.shape

            # OCR 辨識車牌
            results = reader.readtext(img)
            # 篩選車牌候選文字 (信心度大於 20%)
            candidates = [r for r in results if len(r[1].strip()) >= 4 and r[2] > 0.20]

            detected_suspect_crop = None
            detected_suspect_text = ""
            overlay = img.copy()

            for res in candidates:
                bbox, text, prob = res
                clean_text = "".join(text.split()).upper()

                # 畫框與截圖範圍計算
                xs = [int(p[0]) for p in bbox]
                ys = [int(p[1]) for p in bbox]
                pad = 12
                x1, x2 = max(0, min(xs) - pad), min(w, max(xs) + pad)
                y1, y2 = max(0, min(ys) - pad), min(h, max(ys) + pad)

                is_suspect = any(suspect in clean_text for suspect in SUSPECT_PLATES)

                if is_suspect:
                    # 繪製紅色警告框
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 4)
                    cv2.putText(overlay, f"* ALERT: {text} *", (x1, max(30, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    detected_suspect_crop = img[y1:y2, x1:x2]
                    detected_suspect_text = text
                else:
                    # 繪製一般綠色框
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(overlay, text, (x1, max(30, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    time_str = datetime.datetime.now().strftime("%H:%M:%S")
                    record = f"[{time_str}] {text} (信心度:{prob:.0%})"

                    # 防重複寫入機制
                    is_duplicate = False
                    if st.session_state.safe_history:
                        if text in st.session_state.safe_history[0]:
                            is_duplicate = True

                    if not is_duplicate:
                        st.session_state.safe_history.insert(0, record)
                        if len(st.session_state.safe_history) > 5:
                            st.session_state.safe_history.pop()

            # 呈現辨識後的畫格圖
            with col1:
                st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="🔍 即時 AI 畫格辨識疊加圖 (自動更新)", use_column_width=True)

            # 顯示右側歷史與警報紀錄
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
                    st.write("尚未偵測到車牌。請將鏡頭對準車牌。")
        else:
            st.warning("⚠️ 影像解碼失敗，正在重新擷取...")
    except Exception as e:
        st.error(f"⚠️ 處理即時畫面時發生錯誤: {e}")
else:
    with col1:
        st.info("⏳ 正在啟動相機串流並與 Python 進行連結，請允許鏡頭權限...")
