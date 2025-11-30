# extract_faces.py
from mtcnn import MTCNN
import cv2, os, glob
detector = MTCNN()

def crop_save(img_path, out_dir, min_size=50):
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    res = detector.detect_faces(img)
    os.makedirs(out_dir, exist_ok=True)
    idx=0
    for r in res:
        x,y,w,h = r['box']
        if w<min_size or h<min_size: continue
        crop = img[y:y+h, x:x+w]
        import PIL.Image as Image
        Image.fromarray(crop).resize((224,224)).save(f"{out_dir}/{os.path.basename(img_path)[:-4]}_{idx}.jpg")
        idx+=1
    return idx

if __name__=="__main__":
    import sys
    inp = sys.argv[1]  # folder with frames
    out = sys.argv[2]
    files=glob.glob(inp+"/*.jpg")
    for f in files:
        crop_save(f, out)
