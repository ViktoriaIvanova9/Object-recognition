import streamlit as st
import numpy as np
from PIL import Image
import model_development.YOLO.YOLOv3 as yolov3
# import model_development.CNN.cnn_models as cnn

def main():
    st.title("Welcome to Object Detection with COCO")
    
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        image = np.array(image)
        
        st.write("Object recognition with:")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("YOLOv3"):
                output_image = yolov3.detect_objects_yolov3(image)
                st.image(output_image, caption="YOLOv3 Detection", use_container_width=True)
        
        with col2:
            if st.button("CNN"):
                pass
                # output_image = cnn.detect_objects(image)
                # st.image(output_image, caption="CNN Detection", use_container_width=True)
    
if __name__ == "__main__":
    main()