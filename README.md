# Cat vs Dog Image Classification

A Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify images of cats and dogs, trained on the Kaggle **Dogs vs Cats** dataset directly inside Google Colab using `kagglehub`.

## Notebook
Open in Google Colab:
`Cat_Vs_Dog_Image_Classification.ipynb`

## Dataset
- **Source:** [Kaggle – salader/dogsvscats](https://www.kaggle.com/datasets/salader/dogsvscats)
- **Training images:** 20,000 (10,000 cats + 10,000 dogs)
- **Split:** 80% training (16,000) / 20% validation (4,000)
- **Loaded via:** `kagglehub.dataset_download("salader/dogsvscats")`

## Model Architecture
Custom CNN built with `Sequential`:
| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3x3, ReLU, valid padding |
| BatchNormalization | - |
| MaxPooling2D | 2x2, stride 2 |
| Conv2D | 64 filters, 3x3, ReLU |
| BatchNormalization | - |
| MaxPooling2D | 2x2, stride 2 |
| Conv2D | 128 filters, 3x3, ReLU |
| BatchNormalization | - |
| MaxPooling2D | 2x2, stride 2 |
| Flatten | - |
| Dense | 128 units, ReLU |
| Dropout | 0.1 |
| Dense | 64 units, ReLU |
| Dropout | 0.1 |
| Dense | 1 unit, Sigmoid |

- **Input shape:** 256 x 256 x 3
- **Total params:** 14,848,193 (~56.64 MB)
- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Metric:** Accuracy
- **Epochs:** 10

## Preprocessing
- Images loaded with `keras.utils.image_dataset_from_directory`
- Normalized to `[0, 1]` using a custom `process()` function:
  ```python
  def process(image, label):
      image = tf.cast(image / 255., tf.float32)
      return image, label
