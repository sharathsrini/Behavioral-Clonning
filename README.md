<p align="center"><img src="assets/banner.svg" width="100%" alt="Behavioural Cloning: A CNN that learns to steer by watching me drive"></p>

> *A learning project from 2018, kept for reference and no longer maintained. Newer work is on [the project map](https://sharathsrini.github.io/map/).*

No lane detection, no path planner: just a camera image in and a steering angle out. I drove laps of a simulator track, recorded what the three front cameras saw and how I steered, and trained a convolutional network to copy me. Then it drove the track by itself.

### How it works

```mermaid
flowchart LR
    D["Drive laps<br/>record 3 cameras<br/>+ steering"] --> P["Use left and right<br/>cameras with a<br/>steering correction"]
    P --> N["Normalise<br/>crop sky and bonnet<br/>160×320 → 75×320"]
    N --> C["5 conv layers<br/>24·36·48 (5×5, stride 2)<br/>64·64 (3×3)"]
    C --> F["Dense 50 → 10 → 1"]
    F --> S(["Steering angle"])
```

The architecture follows NVIDIA's end-to-end driving network, with ELU activations. Trained with mean squared error and Adam for 5 epochs, holding out 15% of the data for validation.

### Training

<table>
<tr><td width="50%" align="center"><img src="readme/output_3_0.png" width="100%" alt="Recorded steering: mostly near zero, so turns are rare"><br><sub>Recorded steering: mostly near zero, so turns are rare</sub></td><td width="50%" align="center"><img src="readme/output_19_0.png" width="100%" alt="Training and validation loss over epochs"><br><sub>Training and validation loss over epochs</sub></td></tr>
</table>

Most of the recorded data is driving straight, which teaches the model to never turn. Using the side cameras with an offset steering angle gives it many more examples of how to recover toward the centre.

### See it drive

[`video.mp4`](video.mp4) is the model driving track 1 on its own; [`track2.mp4`](track2.mp4) is the harder hill track.

### Run it

```bash
git clone https://github.com/sharathsrini/Behavioral-Clonning.git
cd Behavioral-Clonning
pip install tensorflow keras opencv-python numpy python-socketio eventlet flask pillow
python drive.py model.h5          # then start the simulator in autonomous mode
```

| File | What it does |
|---|---|
| [`Model.py`](Model.py) | Loads the driving log, builds and trains the network |
| [`drive.py`](drive.py) | Serves steering predictions to the simulator |
| [`model.h5`](model.h5) | The trained model |
| [`Behavioral Cloning-Report.pdf`](Behavioral%20Cloning-Report.pdf) | Full write-up |

Built during the Udacity Self-Driving Car Engineer Nanodegree; the simulator is Udacity's.

### Credits

A project of Udacity's Self-Driving Car Engineer Nanodegree. The simulator and `drive.py` are Udacity's. The network follows NVIDIA's *End to End Learning for Self-Driving Cars*, 2016. For how convolution shapes work, see [the guide by Dumoulin and Visin](https://arxiv.org/abs/1603.07285).

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
