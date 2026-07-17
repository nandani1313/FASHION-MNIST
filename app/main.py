import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import os

working_dir = os.path.dirname(os.path.abspath(__file__))
model_path = f"{working_dir}/trained_model/trained_fashion_mnist_model.h5"
#load the pre-trained model
model = tf.keras.models.load_model(model_path)

#define class labels for Fashion MNIST
class_names=['T-shirt/top','Trouser','Pullover','Dress','Coat',
             'Sandal','Shirt','Sneaker','Bag','Ankle boot']

#Function to preprocess the uploaded image
def preprocess_image(uploaded_image):
    img=Image.open(uploaded_image)
    img=img.resize((28,28))
    img=img.convert("L")# convert the grayscale
    #img=ImageOps.invert(img)#for converting the images white bgcolor to black bgcolor
    #normalize the array
    img_array=np.array(img) / 255.0
    img_array=img_array.reshape(1,28,28,1)
    return img_array

#streamlit App
st.title("Fashion Item Classifier")

uploaded_image=st.file_uploader(label="Upload an image...", type=["png","jpg","jpeg"])

if uploaded_image is not None:
    image = Image.open(uploaded_image)
    col1,col2 = st.columns(2)

    with col1:
        resized_img=image.resize((100,100))
        st.image(resized_img,caption="uploaded image")

    with col2:
        if st.button("classify"):
            # preprocess the uploaded image
            img_array=preprocess_image(uploaded_image)
            # Make a prediction using the pre-trained model
            result=model.predict(img_array)
            result=tf.nn.softmax(result).numpy()
            # st.write(str(result))
            predicted_class=np.argmax(result)
            prediction=class_names[predicted_class]

            st.success(f"Prediction: {prediction}")