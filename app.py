from fastapi import FastAPI, UploadFile, File
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import json

app = FastAPI(
    title="Fashion MNIST API - Local",
    description="رفع صورة 28x28 ويعرفلك نوع الملابس فوراً",
    version="1.0"
)

# تحميل المودل والكلاسات
print("جاري تحميل المودل...")
model = keras.models.load_model('fashion_model.h5')
with open('class_names.json', 'r', encoding='utf-8') as f:
    class_names = json.load(f)

@app.get("/")
def home():
    return {"message": "API شغال! روح على http://127.0.0.1:8000/docs وجرب رفع صورة"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # قراءة الصورة
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert('L')  # تحويل لـ Grayscale
    img = img.resize((28, 28))
    
    # تحويل لـ array وتطبيع
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 28, 28)  # batch dimension
    
    # التنبؤ
    prediction = model.predict(img_array, verbose=0)
    class_idx = np.argmax(prediction[0])
    confidence = float(prediction[0][class_idx]) * 100
    
    return {
        "predicted_class": class_names[class_idx],
        "confidence_percent": round(confidence, 2),
        "all_probabilities": {class_names[i]: round(float(prediction[0][i]*100), 2) for i in range(10)}
    }