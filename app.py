import streamlit as st
import cv2
import numpy as np
import os

# ڕێکخستنی شێوەی پەڕەکە
st.set_page_config(page_title="AI Face Detector (Pro)", page_icon="📸", layout="wide")

CASCADE_PATH = "haarcascade_frontalface_default.xml"

def detect_faces_pro(image_file):
    # خوێندنەوەی فایلەکە بێ کێشە
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    img_cv = cv2.imdecode(file_bytes, 1)
    
    # ١. گۆڕینی وێنەکە بۆ ڕەش و سپی
    gray_img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    # ٢. تەکنیکی هاوسەنگکردنی ڕووناکی (ئەمە نهێنییەکەیە بۆ وێنەی قەرەباڵغ و تاریک)
    gray_img = cv2.equalizeHist(gray_img)
    
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    
    # ٣. پارامێتەرە زۆر هەستیارەکان بۆ گرتنی دەموچاوە بچووکەکانیش
    faces = face_cascade.detectMultiScale(
        gray_img, 
        scaleFactor=1.04,   # زۆر بە وردی و هەنگاوی بچووک دەگەڕێت
        minNeighbors=4,     # باڵانسێکی باش لە نێوان دۆزینەوەی دەموچاو و دوورکەوتنەوە لە هەڵە
        minSize=(15, 15),   # ڕێگە دەدات دەموچاوی زۆر بچووکیش بناسرێتەوە
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    # کێشانی چوارگۆشەی سەوز بە دەوری دەموچاوەکاندا
    for (x, y, w, h) in faces:
        cv2.rectangle(img_cv, (x, y), (x+w, y+h), (0, 255, 0), 3)
        
    final_img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return final_img, len(faces)

# دیزاینی ڕووکاری وێبسایتەکە
st.title("📸 سیستەمی زیرەکی ژماردنی دەموچاو (Pro Version)")
st.markdown("ئەم پڕۆژەیە **OpenCV** بەکاردەهێنێت لەگەڵ تەکنیکی پێشکەوتووی (Histogram Equalization) بۆ شیکردنەوەی وێنەی قەرەباڵغ.")

if not os.path.exists(CASCADE_PATH):
    st.error(f"⚠️ فایلەکە نەدۆزرایەوە! تکایە فایلی `{CASCADE_PATH}` بپشکنە.")
    st.stop()

tab1, tab2 = st.tabs(["📤 ئەپلۆدکردنی وێنە", "📷 وێنەگرتن بە کامێرا"])

with tab1:
    uploaded_file = st.file_uploader("وێنەیەکی قەرەباڵغ لێرە دابنێ...", type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.image(uploaded_file, caption="وێنەی ڕەسەن", use_container_width=True)
            
        with col2:
            with st.spinner("لە شیکردنەوەدایە..."):
                uploaded_file.seek(0)
                processed_img, face_count = detect_faces_pro(uploaded_file)
                st.image(processed_img, caption="ئەنجامی شیکاری AI", use_container_width=True)
                
        if face_count > 0:
            st.success(f"✅ ژیری دەستکرد توانی **{face_count}** دەموچاو لەم وێنەیەدا بدۆزێتەوە!")
        else:
            st.warning("⚠️ هیچ دەموچاوێک نەدۆزرایەوە.")

with tab2:
    st.info("دەتوانیت ڕاستەوخۆ کامێرای لاپتۆپەکەت بەکاربهێنیت.")
    camera_photo = st.camera_input("وێنەیەک بگرە 📸")
    
    if camera_photo is not None:
        camera_photo.seek(0)
        processed_img, face_count = detect_faces_pro(camera_photo)
        
        st.image(processed_img, caption="ئەنجامی کامێرا", use_container_width=True)
        if face_count > 0:
            st.success(f"✅ توانرا **{face_count}** دەموچاو بناسرێتەوە!")
        else:
            st.warning("⚠️ هیچ دەموچاوێک نەدۆزرایەوە. تکایە با ڕووناکییەکە باش بێت و سەیری کامێراکە بکە.")

st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>Project 3: Face Detection (Optimized for Crowds)</p>", unsafe_allow_html=True)