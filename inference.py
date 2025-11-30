# inference.py
import cv2, numpy as np, tensorflow as tf, os
from mtcnn import MTCNN
from tensorflow.keras.models import load_model
from PIL import Image

model = load_model('xception_deepfake.h5')
detector = MTCNN()

def score_frame(img):
    res = detector.detect_faces(img)
    if not res: return None
    x,y,w,h = res[0]['box']
    crop = img[y:y+h, x:x+w]
    crop = Image.fromarray(crop).resize((224,224))
    arr = np.array(crop)/255.0
    return float(model.predict(arr[None])[0,0])

def score_video(video_path, sample_every=10):
    cap=cv2.VideoCapture(video_path)
    i=0; scores=[]
    while True:
        ret,frame=cap.read()
        if not ret: break
        if i % sample_every == 0:
            s=score_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if s is not None: scores.append(s)
        i+=1
    cap.release()
    if not scores: return None
    avg = sum(scores)/len(scores)
    return avg  # closer to 1 -> fake (model trained that way)

if __name__=="__main__":
    import sys
    v=sys.argv[1]
    print("Score:", score_video(v, sample_every=15))
