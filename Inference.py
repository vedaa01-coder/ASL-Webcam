import cv2, numpy as np, onnxruntime as ort
from PIL import Image
from pathlib import Path
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

from pathlib import Path
DATA_DIR = "data/asl_alphabet_train/asl_alphabet_train"
labels = sorted(p.name for p in Path(DATA_DIR).iterdir() if p.is_dir())
print("labels =", labels)      # should show 29 items: 'A', 'B', …, 'space'
print("label count =", len(labels))
# load label names from the ASL data folder
label_names = sorted([p.name for p in Path("data/asl_alphabet_train").iterdir()])

# preprocessing pipeline
tfm = Compose([
    Resize((64, 64)),
    ToTensor(),
    Normalize([0.5]*3, [0.5]*3)
])

# load quantised model
sess = ort.InferenceSession("asl_mobilenet.onnx")

# open webcam
cap = cv2.VideoCapture(0, cv2.CAP_ANY)   

if not cap.isOpened():
    raise RuntimeError("Webcam could not be opened")

while True:
    ok, frame = cap.read()
    if not ok:
        print("⚠️  frame read failed, continuing")
        continue                      # don’t break – keep trying
    h, w, _ = frame.shape
    r = min(h, w)            # size of the square
    y0 = (h - r) // 2
    x0 = (w - r) // 2
    frame = frame[y0:y0+r, x0:x0+r]

    # ---------- inference ----------
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = tfm(Image.fromarray(img)).unsqueeze(0).numpy()
    pred = sess.run(None, {"input": tensor})[0].argmax()
    letter = labels[pred]

    # ---------- display ----------
    cv2.putText(frame, letter, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
    cv2.imshow("ASL recognizer  (Esc quits)", frame)

    if cv2.waitKey(1) & 0xFF == 27:   # Esc key
        break

cap.release()
cv2.destroyAllWindows()
