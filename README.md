# Urdu Handwritten Digits (0-5) Recognition: Feedforward Neural Network

Lab 10 (Local Edition), Programming for AI (CS3703).
A feedforward neural network (MLP) built with PyTorch that classifies 28 x 28 images of handwritten Urdu digits 0 to 5.

**Author:** YOUR NAME (YOUR ROLL NUMBER)  <!-- fill in before submitting -->

## Results (fill these in from your notebook output)

| Metric | Value |
|--------|-------|
| Test accuracy | 91.11 % |
| Best validation accuracy | 95.56 % |
| Trainable parameters | 111,014 |

## Architecture

```
Input    : 784 neurons (28 x 28 image, flattened)
Hidden 1 : 128 neurons + ReLU
Hidden 2 :  64 neurons + ReLU
Hidden 3 :  32 neurons + ReLU
Output   :   6 neurons (digits 0-5, softmax inside the loss)
```

Training: SGD (lr = 0.01, momentum = 0.9), CrossEntropyLoss, 50 epochs, batch size 32, split 70 / 15 / 15.

## What I observed

The network reached 91.11 % test accuracy (41 of 45 images) and 95.56 % best validation accuracy, far above the 16.7 % of random guessing. Digits 0, 1 and 5 were classified perfectly; digit 2 was confused most (recall 0.62: three of eight 2s were predicted as 3), and one digit 4 was also predicted as 3, so the network over-predicts digit 3. Training accuracy ended at 98.57 % against 93.33 % validation accuracy, a mild sign of overfitting that is expected with only 210 training images and 111,014 parameters. In the depth experiment (30 epochs) 1 hidden layer and 2 hidden layers both scored 91.11 % and 3 hidden layers scored 86.67 %, so extra depth did not help; with a 45-image test set one image is worth 2.2 points, so these differences are not strong evidence.

### Practice tasks (test set of 45 images)

| Experiment | Parameters | Best val acc | Test acc |
|-----------|-----------:|-------------:|---------:|
| Hidden (256, 128, 64) | 242,502 | 93.33 % | 95.56 % |
| Hidden (64, 32) | 52,518 | 95.56 % | 91.11 % |
| SGD, baseline 784-128-64-32-6 (reaches 90 % val at epoch 32) | 111,014 | 95.56 % | 95.56 % |
| Adam lr=0.001 (reaches 90 % val at epoch 9) | 111,014 | 95.56 % | 91.11 % |
| Dropout 0.2 after each ReLU | 111,014 | 95.56 % | 88.89 % |
| Shuffled training labels | 111,014 | 28.89 % | 22.22 % |

* **Adam vs SGD:** Adam learned much faster (90 % validation accuracy by epoch 9 versus epoch 32) and ended at the same best validation accuracy.
* **Dropout:** it did not improve results on this tiny dataset (test 88.89 %).
* **Shuffled labels:** accuracy collapsed to about chance (22.22 % test; training accuracy stayed at 16.7 %), because the labels no longer have any relationship with the images, so there is no pattern to learn.
* **Hand check:** for the real network, neuron 0 of `fc1` computed manually from `model.fc1.weight[0]` and `model.fc1.bias[0]` equals PyTorch's value (-0.102257).
* Runs with different seeds or loader shuffling can move test accuracy by several points (the baseline scored 91.11 % in the main run and 95.56 % when re-run in the practice cell), so treat single numbers with caution.

### Test Yourself answers

* **2.1** The largest pixel is 255, so after dividing it becomes 1.0. Small inputs keep numbers in the network small and training stable.
* **2.2** Yes, 50 images per digit (35 per digit in the training split), so the classes are balanced. With imbalance, a model could score high accuracy by favouring the big class while performing badly on the others.
* **3.1** For x = [2, 0]: z1 = [1.5, 1.5], a1 = [1.5, 1.5], z2 = [4.5, -0.25]; class 0 wins with probability about 0.99.
* **3.2** ReLU outputs 0 for a negative signal, so that neuron is silent and passes nothing on; positive signals pass unchanged.
* **4.1** fc1: 784 x 128 = 100,352 weights + 128 biases = 100,480 parameters.
* **4.2** Far more parameters than images lets the network memorise the training images instead of learning general patterns (overfitting).
* **5.1** Without ReLU the manual calculation is a different function from the PyTorch model, so `np.allclose` returns False.
* **7.1** `loss.backward()` computes gradients used for learning; validation must only measure performance, so we skip it. `torch.no_grad()` turns off gradient tracking, saving memory and time and preventing accidental learning.
* **8.1** Overfitting: the network has memorised the training data but does not generalise to new images.
* **9.1** Digit 2 was mistaken for digit 3 three times (the most common confusion), and one 4 was also predicted as 3 (see `outputs/confusion_matrix.png`). I did not inspect the individual images to explain why.
* **12.1** The deeper network did not win (3 layers 86.67 % vs 91.11 % for 1 and 2 layers). With only 45 test images a difference of one or two images is not trustworthy, so depth is not clearly helping here.

### Dataset note

Only the 50 original images per class (`base/` folder, digits 0 to 5, 300 images) of the supplied Urdu digits dataset were used, matching the lab's 300-image setup. The 550-per-class `images/` folder contains augmented copies, and splitting those randomly would put near-duplicates of training images into the test set and inflate accuracy.

## How to run

```bash
# 1. create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# 2. install the libraries
pip install -r requirements.txt

# 3. put the dataset here:  data/urdu_digits_0_5/0 ... 5
# 4. open feedforward_urdu_digits.ipynb in VS Code and choose Run All
```

## Files

| File | Description |
|------|-------------|
| `feedforward_urdu_digits.ipynb` | Full lab notebook |
| `requirements.txt` | Python libraries needed |
| `outputs/urdu_digit_3layer_model.pth` | Trained weights (state_dict) |
| `outputs/training_history.json` | Loss, accuracy per epoch and final results |
| `outputs/training_curves.png` | Loss and accuracy plots |
| `outputs/confusion_matrix.png` | Test-set confusion matrix |
| `outputs/feedforward_trace.png` | One image travelling through the layers |

## Load the trained model

```python
import torch
# first copy the UrduDigitNet class definition from the notebook into your script

model = UrduDigitNet()
model.load_state_dict(torch.load("outputs/urdu_digit_3layer_model.pth", map_location="cpu"))
model.eval()
with torch.no_grad():
    digit = model(image_tensor).argmax(dim=1).item()   # image_tensor shape: (1, 784)
```
