# MNIST Digit Classification

My **first machine learning project**: a neural network that classifies handwritten digits (0–9) from the **MNIST** dataset. Built with **TensorFlow/Keras**.

---

## Project Overview

This project trains a **multi-layer perceptron (MLP)** to recognize handwritten digits from 28×28 grayscale images. It goes through the full pipeline: load data, preprocess, build and train the model, evaluate, and save it. The model reaches **~97.5% test accuracy**, which is a solid result for a first project.

---

## The Architecture

The model is a **fully connected network** (no convolutions):

| Layer   | Output shape | Parameters |
|--------|--------------|------------|
| Flatten | (784,)      | 0          |
| Dense (L1) | (128,)  | 100,480    |
| Dense (L2) | (64,)   | 8,256      |
| Dense (L3) | (10,)   | 650        |

- **Hidden layers:** ReLU activation for non-linearity.
- **Output layer:** **Linear** activation (raw logits), not Softmax. I use **SparseCategoricalCrossentropy** with `from_logits=True` and apply **Softmax** only when making predictions. Doing Softmax inside the loss can lead to **rounding errors** and numerical instability; keeping the last layer linear and using `from_logits=True` is the recommended approach in Keras and avoids that.

**Total parameters:** 109,386 (~427 KB).

---

## Key Technical Learnings

### Data preprocessing

- **Normalization:** Pixel values are in `[0, 255]`. I scale them to `[0, 1]` by dividing by `255.0` so the optimizer behaves better and training is more stable.

### Overfitting

- Training accuracy (~99.4%) ends up a bit higher than test accuracy (~97.5%), so there is **mild overfitting**. For a first project, that’s normal and acceptable.

### Optimization

- **Adam** optimizer with learning rate **1e-3** — a standard choice that worked well.
- **Loss:** SparseCategoricalCrossentropy with `from_logits=True` to match the linear output layer (see above).

### Evaluation

- I report **accuracy** and **cross-entropy loss** on the test set. Accuracy is the main metric; loss gives a sense of confidence and calibration.

---

## Results

| Split | Accuracy | Loss  |
|-------|----------|--------|
| **Train** (final epoch) | ~99.4% | ~0.018 |
| **Test**                | **97.54%** | 0.1027 |

(10 epochs of training.)

### Accuracy and loss

![Accuracy and loss](images/accuracy.png)

### Example prediction

![Example prediction](images/prediction.png)


---

## How to Run

**Requirements:** Python 3.x with TensorFlow (and NumPy, Matplotlib for the notebook).

1. **Clone the repo** (or download the notebook):
   ```bash
   git clone https://github.com/octavian202/MNIST.git
   cd mnist
   ```

2. **Install dependencies** (if needed):
   ```bash
   pip install tensorflow numpy matplotlib
   ```

3. **Run the notebook:** Open `mnist.ipynb` in Jupyter or VS Code and run all cells. The first run will download MNIST, train the model, evaluate it, and can save it as `mnist_model.keras`.

4. **Optional:** Load a saved model with:
   ```python
   model = tf.keras.models.load_model('mnist_model.keras')
   ```

---

## Repository structure

```
mnist/
├── README.md
├── mnist.ipynb
├── images/
│   ├── accuracy.png
│   └── prediction.png
└── mnist_model.keras   # optional, from model.save()
```
