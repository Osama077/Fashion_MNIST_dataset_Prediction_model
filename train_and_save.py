import tensorflow as tf
from tensorflow import keras
import numpy as np
import json

print("جاري تحميل Fashion MNIST...")
fashion_mnist = keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# تطبيع الصور
train_images = train_images / 255.0
test_images = test_images / 255.0

# أسماء الكلاسات
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# بناء نفس المودل اللي في النوت بوك
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("بدء التدريب... (10 epochs)")
model.fit(train_images, train_labels, epochs=10)

# تقييم المودل
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"دقة الاختبار: {test_acc:.4f}")

# حفظ المودل والكلاسات
model.save('fashion_model.h5')
with open('class_names.json', 'w') as f:
    json.dump(class_names, f)

print("تم حفظ المودل في fashion_model.h5")
print("تم حفظ أسماء الكلاسات في class_names.json")
print("كل حاجة جاهزة للـ API")