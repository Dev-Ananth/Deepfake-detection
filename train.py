# train.py
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, optimizers

train_dir = "data/train"  # train/real, train/fake
val_dir = "data/val"

img_size=(224,224)
base = Xception(weights='imagenet', include_top=False, input_shape=(*img_size,3))
base.trainable = False

x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.4)(x)
out = layers.Dense(1, activation='sigmoid')(x)
model = models.Model(base.input, out)
model.compile(optimizer=optimizers.Adam(2e-4), loss='binary_crossentropy', metrics=['accuracy'])

train_gen = ImageDataGenerator(rescale=1./255, horizontal_flip=True).flow_from_directory(train_dir, target_size=img_size, batch_size=16, class_mode='binary')
val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(val_dir, target_size=img_size, batch_size=16, class_mode='binary')

model.fit(train_gen, validation_data=val_gen, epochs=8)
model.save('xception_deepfake.h5')
# Optional: unfreeze some base layers and fine-tune
