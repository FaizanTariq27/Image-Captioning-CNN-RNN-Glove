# Image Captioning with CNN and RNN (GloVe)

Image captioning in PyTorch, using CNN feature extraction, LSTM/GRU decoders and GloVe embeddings on the MS COCO 2014 dataset.

## 📌 About the Project

This project builds a model that writes a short sentence describing a photo. A pretrained CNN turns each image into a feature vector, and a recurrent decoder uses that vector to generate the caption one word at a time. It compares different encoders, decoders and word embeddings to see how each choice affects training and caption quality.

## ✨ What's Inside

- **CNN encoders:** frozen ResNet18 (512-d) and MobileNetV2 (1280-d) feature extraction
- **Recurrent decoders:** LSTM and GRU compared on the same setup
- **GloVe embeddings:** pretrained 300d word vectors in the final model
- **Caption pipeline:** cleaning, vocabulary building and padded batches
- **Greedy decoding:** captions generated word by word for random test images
- **Visualizations:** sample images shown with their predicted captions

## 📂 Dataset

| Dataset | Description | Size |
|---|---|---|
| Mini COCO 2014 (Kaggle) | Everyday photos with about 5 captions each | 18,783 images / 93,950 captions |

Images are resized to 224×224 and normalised with ImageNet statistics. Captions are lower-cased, stripped of punctuation and wrapped with `startseq` and `endseq`. The vocabulary has 12,973 words and the longest caption has 51 tokens.

## 🧠 Models

| Model | Encoder | Embedding | Decoder |
|---|---|---|---|
| A | ResNet18 (512-d) | Learned, 256-d | LSTM |
| B | ResNet18 (512-d) | Learned, 256-d | GRU |
| C | MobileNetV2 (1280-d) | GloVe 6B, 300-d | GRU |

All models use 256 hidden units. The word embedding is joined with the image feature at every time step.

## 📊 Results

| Model | Epoch 1 Loss | Epoch 2 Loss |
|---|---|---|
| A: ResNet18 + LSTM | 3.6787 | 2.9468 |
| B: ResNet18 + GRU | 3.6634 | 3.0097 |
| C: MobileNetV2 + GloVe + GRU | 3.8633 | 3.1982 |

Training used Adam (learning rate 0.001), batch size 32 and 2 epochs.

## 💡 Key Takeaways

- Training was stable in all three runs, with the loss falling steadily.
- The LSTM baseline reached the lowest loss; the GloVe model finished slightly higher.
- Model C changed both the encoder and the embedding, so its result cannot be credited to GloVe alone.
- The models name the main scene or object well (tennis, pizza, kitchen, dog with a frisbee).
- Captions sometimes repeat words ("a clock tower with a clock tower") or name the wrong object.

## 🔭 Future Improvements

- Beam search or a repetition penalty for better captions
- Attention over spatial CNN features
- Validation split with BLEU and CIDEr scores
- Longer training with early stopping
- Change one factor at a time (encoder or embedding) for a fair comparison

## 🛠️ Tech Stack

Python · PyTorch · Torchvision · kagglehub · scikit-learn · NumPy · Matplotlib · GloVe

## 📁 Project Structure

```
├── Image_Captioning_CNN_RNN_GloVe.ipynb
├── Image_Captioning_Project_Report.pdf
└── README.md
```

## 🚀 How to Run

1. Open `Image_Captioning_CNN_RNN_GloVe.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → GPU**.
3. Upload `glove.6B.300d.txt` to `/content/` (needed for the GloVe model).
4. Click **Runtime → Run all**.

The dataset and pretrained CNN weights download automatically.

## 📄 Report

See [the full report](https://github.com/FaizanTariq27/image-captioning-cnn-rnn-glove/blob/main/Image_Captioning_Project_Report.pdf) for details.

## 👤 Author

Faizan Tariq, Computer Science

## 📜 Usage

You can use this project for educational purposes.
