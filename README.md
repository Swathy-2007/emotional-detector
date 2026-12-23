# AI-Based Real-Time Facial Emotion Detection System Using CNN and OpenCV

## Introduction
This project detects faces from a laptop webcam and classifies the visible facial
expression as Angry, Disgust, Fear, Happy, Sad, Surprise or Neutral. The output is a
**predicted facial expression**, not a confirmed emotional state.

## Problem statement
Reading facial expressions manually is slow and subjective. The task is to build a system
that predicts expressions automatically, in real time, on an ordinary CPU-only laptop.

## Existing system
Expressions are judged by human observers, or by older programs that use hand-designed
features (such as LBP or HOG) with a classifier such as SVM. Some are paid cloud services.

## Limitations of the existing system
- Human observation is slow, inconsistent and hard to scale.
- Hand-designed features are sensitive to lighting and pose.
- Cloud services need internet access and send face images off the device.

## Proposed system
A Haar Cascade finds faces, and a CNN trained on FER-2013 learns features directly from
the pixels. Everything runs locally.

## Objectives
- Train a seven-class CNN and evaluate it on unseen test images.
- Predict expressions for one or more faces from a live webcam.
- Show results and model performance in a simple dashboard.

## System architecture
    Training: FER-2013 -> 48x48 gray -> normalize -> CNN -> models/emotion_cnn.keras
    Live:     Webcam -> Haar Cascade -> crop face -> 48x48 gray -> normalize
              -> CNN -> label + confidence -> OpenCV window / Streamlit

| File | Purpose |
|---|---|
| config.py | Paths, class order, training settings |
| utils.py | Preprocessing, model loading, camera, prediction |
| train.py | Training and evaluation |
| webcam.py | OpenCV real-time detection |
| app.py | Streamlit dashboard |

## Technologies
Python 3.11, TensorFlow/Keras, OpenCV, NumPy, Pandas, Matplotlib, Scikit-learn, Streamlit.

## Dataset
FER-2013 contains 35,887 grayscale face images of size 48x48 in seven classes (the Kaggle
folder version has train and test folders). The classes are imbalanced: Disgust is very
rare. Some images are mislabelled or unclear. 10% of the training images are held out for
validation (stratified). The test folder is used only for final evaluation.

## CNN architecture
| Stage | Layers | Output size |
|---|---|---|
| Input | 48x48 grayscale, random flip/rotation/zoom (training only) | 48x48x1 |
| Block 1 | 2 x (Conv 32, BatchNorm, ReLU), MaxPool, Dropout 0.25 | 24x24x32 |
| Block 2 | Same with 64 filters | 12x12x64 |
| Block 3 | Same with 128 filters | 6x6x128 |
| Classifier | Flatten, Dense 256, BatchNorm, ReLU, Dropout 0.5 | 256 |
| Output | Dense with Softmax | 7 |

Convolutions find patterns, ReLU adds non-linearity, pooling shrinks the maps, batch
normalization stabilizes training and dropout reduces overfitting. Training uses Adam and
categorical cross-entropy, with EarlyStopping, ModelCheckpoint and ReduceLROnPlateau.

## Installation (Windows 11, PowerShell)
Install 64-bit Python 3.11 from python.org (include the "py launcher"). In Antigravity use
**File > Open Folder**, choose `Emotion_Detection`, then open a terminal. No activation
script is needed.

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

## Execution
1. Download the dataset (see `dataset/README.md`), then:

       Expand-Archive -Path .\archive.zip -DestinationPath .\dataset -Force

2. Check that the whole pipeline works (1 epoch; the model will be weak):

       .\.venv\Scripts\python.exe train.py --epochs 1

3. Full training. On a CPU this can take several hours, depending on the processor.
   Keep the laptop plugged in and stop it from sleeping. Intel Iris Xe is not used.

       .\.venv\Scripts\python.exe train.py
       .\.venv\Scripts\python.exe train.py --epochs 25 --batch-size 32
       .\.venv\Scripts\python.exe train.py --class-weights

   Each run replaces the previous model. Choose ONE of the commands above.
4. Webcam (press Q to quit; click the video window first):

       .\.venv\Scripts\python.exe webcam.py
       .\.venv\Scripts\python.exe webcam.py --camera 1

5. Dashboard (opens at http://localhost:8501; Ctrl+C stops it):

       .\.venv\Scripts\python.exe -m streamlit run app.py

## Beginner guide
Extract the ZIP, open the folder, install, add the dataset, run the 1-epoch check, run
full training, then try the webcam and dashboard. Run commands from the project folder.

## Expected output
Training prints per-epoch accuracy and loss, then a classification report, and fills
`outputs/`. The webcam window draws a box and a label with a confidence score on each face,
or shows "No face detected". The dashboard shows seven score cards, a live video, a
distribution chart and test results. Accuracy depends on your training run.

## Troubleshooting
| Problem | Fix |
|---|---|
| `py` not recognized or 3.11 missing | Install Python 3.11, reopen the terminal |
| pip finds no TensorFlow version | Use 64-bit Python 3.11 |
| TensorFlow "DLL load failed" | Install the latest Microsoft Visual C++ x64 Redistributable |
| Install fails with a long-path error | Move the project to a short path such as C:\ED |
| Dataset missing | `dataset\train` must exist directly inside `dataset` |
| No trained model | Run train.py |
| Camera will not open | Close Teams/Zoom, enable camera access for desktop apps, try index 1 |
| `cv2.imshow` or CascadeClassifier error | Keep only `opencv-python==4.10.0.84`; delete .venv and reinstall |
| Out of memory | Use `--batch-size 32` and close other programs |
| Port 8501 busy | Add `--server.port 8502` |

## Advantages
Runs offline on a CPU after setup, handles multiple faces, keeps video on the laptop and
uses small, readable code.

## Limitations
- FER-2013 is small, noisy and imbalanced, so accuracy is limited.
- Haar Cascade can miss side, tilted or poorly lit faces.
- Performance can differ across age groups, skin tones and cultures.
- It should not be used to judge people in hiring, policing, exams or health decisions.
- Ask for consent before pointing the camera at other people.

## Future enhancements
A stronger face detector, transfer learning, a more balanced dataset, smoothing over
several frames, and a TensorFlow Lite version.
