# Real-Time Face Detection and Counting

A Python program that uses a webcam to detect faces and count how many people are in front of the camera. It uses a pre-trained deep learning model through OpenCV, and everything runs on your own computer.

## Features

- Detects several faces at once and draws a green box around each one
- Shows the number of faces on the live video
- Shows the speed in frames per second (FPS)
- Works without internet after installation, because the model is included
- Does not save or send any video
- Uses the Windows camera driver automatically, and also has a mode for Linux and macOS

## How it works

```
Webcam frame
     |
Resize to 300 x 300 and prepare the colours
     |
Face detection model (SSD, Caffe)
     |
Keep results with more than 50% confidence
     |
Draw boxes, count the faces and show the video
```

These steps repeat for every frame until you press `q`.

| Setting | Value |
|---|---|
| Model | SSD face detector from OpenCV (`res10_300x300_ssd`) |
| Input size | 300 x 300 pixels |
| Confidence limit | 0.5 |
| Requested camera size | 640 x 480 |

## Tech stack

- Python
- OpenCV 4, with its deep learning module (`cv2.dnn`)
- Pre-trained Caffe model

## Project structure

```
Camera/
  README.md
  requirements.txt                               Python package
  Mini Project/
    camera.py                                    Main program
    deploy.prototxt                              Model structure
    res10_300x300_ssd_iter_140000.caffemodel     Trained model
```

Keep the three files in `Mini Project` together. The program looks for the model next to `camera.py`.

## Setup

You need Python 3.9 or newer, Git and a webcam. The commands are for Windows PowerShell.

```powershell
git clone https://github.com/dheerajkurri/Camera.git
cd Camera
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python "Mini Project\camera.py"
```

A window opens with the live video. Click on it and press **q** to close the program.

> **Use OpenCV 4.** OpenCV 5 no longer includes the function that loads this type of model. `requirements.txt` installs the correct version.

## Troubleshooting

| Message or problem | What to do |
|---|---|
| `Webcam not detected` | Close other apps that use the camera, such as Zoom or Teams, and allow camera access in Windows settings |
| You have more than one camera | In `camera.py`, change `init_webcam(0)` to `init_webcam(1)` |
| `no attribute 'readNetFromCaffe'` | OpenCV 5 is installed. Run `pip install "opencv-python<5"` |
| `Failed to load DNN model` | Check that all three files are in the `Mini Project` folder |
| Faces are missed | Improve the light, or lower `CONFIDENCE_THRESHOLD` to `0.4` |
| Objects are counted as faces | Raise `CONFIDENCE_THRESHOLD` to `0.6` or `0.7` |

## Limitations

- It counts faces in each frame. It does not recognise who a person is.
- It does not count unique visitors, so a person who leaves and returns is counted again.
- Faces that are turned away, covered, very small or in poor light may be missed.

## Future work

- Move to a newer model that works with OpenCV 5, such as YuNet
- Give each person a number and count unique visitors
- Save the count with the time to a CSV file
- Alert when there are too many people in a room

## Author

**K.Dheeraj**
B.Tech Computer Science and Engineering (Cyber Security)
