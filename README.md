# camera-gesture-scroll

Scroll through webtoons (or any page) by pointing at your webcam. MediaPipe tracks your index finger, and tilting it up or down scrolls the window under your cursor. The steeper the angle, the faster it scrolls.

A preview window shows the finger angle, the scroll direction and speed. Press `q` in it to quit.

## Run it

Use Python 3.9 to 3.12. `mediapipe` is pinned to 0.10.21 because newer releases removed the `mp.solutions` hands API this script uses.

```
pip install -r requirements.txt
python main.py
```

On macOS, give your terminal camera and Accessibility permission so it can read the webcam and send scroll events.
