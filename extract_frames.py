# extract_frames.py
import cv2, os, sys, tqdm

def extract_frames(video_path, out_dir, every_n=5):
    os.makedirs(out_dir, exist_ok=True)
    vid=cv2.VideoCapture(video_path)
    i=0; saved=0
    while True:
        ret,frame=vid.read()
        if not ret: break
        if i % every_n == 0:
            cv2.imwrite(f"{out_dir}/{saved:06d}.jpg", frame)
            saved+=1
        i+=1
    vid.release()
    return saved

if __name__=="__main__":
    video, out = sys.argv[1], sys.argv[2]
    print("Saved:", extract_frames(video,out,int(sys.argv[3]) if len(sys.argv)>3 else 5))
