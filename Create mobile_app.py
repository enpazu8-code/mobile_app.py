import streamlit as st
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import spacy
import time

# ページ設定
st.set_page_config(page_title="AI Prompt Forensics", page_icon="🔍", layout="centered")

@st.cache_resource
def load_models():
    # モデルの読み込み（キャッシュを利用して高速化）
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "Salesforce/blip-image-captioning-base"
    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id).to(device)
    # spacyモデルのロード
    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        import os
        os.system("python -m spacy download en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")
    return processor, model, nlp, device

# UI表示
st.title("🔍 AI Prompt Forensics")
st.write("Galaxy S22対応 プロンプト逆推定プロトタイプ")

with st.spinner("AIモデル準備中..."):
    processor, model, nlp, device = load_models()

uploaded_file = st.file_uploader("画像をアップロードまたは撮影", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, use_container_width=True)
    
    if st.button("解析を実行"):
        with st.spinner("解析中..."):
            start_time = time.time()
            
            # AI推論
            inputs = processor(image, return_tensors="pt").to(device)
            out = model.generate(**inputs, max_new_tokens=40)
            caption = processor.decode(out[0], skip_special_tokens=True)
            
            # NLP解析
            doc = nlp(caption)
            subjects = [t.text for t in doc if t.pos_ in ["NOUN", "PROPN"]]
            moods = [t.text for t in doc if t.pos_ == "ADJ"]
            
            # プロンプト構築
            prompt = f"{', '.join(subjects)}, {', '.join(moods)}, ultra detailed, 8k, masterpiece"
            
            st.success(f"解析完了! ({round(time.time() - start_time, 2)}秒)")
            st.subheader("推定プロンプト")
            st.code(prompt)
            st.subheader("Negative Prompt")
            st.code("blurry, low quality, text, watermark, logo, distorted, lowres")
