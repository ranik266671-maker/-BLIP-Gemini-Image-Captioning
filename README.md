# BLIP + Gemini AI Image Captioning System

## Project Overview

The **BLIP + Gemini AI Image Captioning System** is an AI/ML project that automatically generates natural-language descriptions of images.

It uses the BLIP (Bootstrapping Language-Image Pre-training) model to generate image captions and Google Gemini AI to improve the clarity and fluency of those captions.

Users can upload an image through a Streamlit web interface and view the generated captions.

## Features

- Automatic image caption generation using BLIP.
- Caption enhancement using Google Gemini AI.
- Interactive web interface built with Streamlit.
- Support for JPG, JPEG, and PNG images.
- Batch caption generation on COCO validation images.
- BLEU and METEOR evaluation metrics.
- Performance comparison graph.

## Technologies Used

- Python
- PyTorch
- BLIP (Salesforce)
- Google Gemini AI
- Hugging Face Transformers
- Streamlit
- NLTK
- Matplotlib
- NumPy
- MS COCO Dataset

## Project Architecture

1. User uploads an image.
2. BLIP processes the image and generates an initial caption.
3. Gemini receives the BLIP caption and attempts to improve its wording.
4. The application displays both captions.
5. If Gemini is unavailable, the application displays the original BLIP caption.

## Project Structure

```text
BLIP_Gemini_Image_Captioning/
│
├── model/
│   └── blip_model.py
│
├── dataset/
│   ├── train2017/
│   ├── val2017/
│   └── annotations/
│
├── outputs/
│   ├── predictions.json
│   ├── evaluation_results.txt
│   └── comparison.png
│
├── app.py
├── streamlit_app.py
├── gemini_model.py
├── evaluation.py
├── comparison.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md


## Installation

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Open the Project Folder

```bash
cd BLIP_Gemini_Image_Captioning
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.env` file in the project directory.

Add your Gemini API key:

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

Never upload your actual API key to GitHub.

### 5. Run the Web Application

```bash
streamlit run streamlit_app.py
```

The Streamlit application will open in your browser.

## Dataset

This project uses the **Microsoft COCO 2017 Dataset** for image captioning evaluation.

The validation dataset contains 5,000 images. The current evaluation experiment uses a subset of 20 images.

Dataset images and annotation files should be downloaded separately. They are not included in this repository because of their large size.

## Model Evaluation

The models were evaluated using:

- BLEU Score
- METEOR Score

### Experimental Results

| Evaluation Metric | BLIP | BLIP + Gemini |
|---|---:|---:|
| BLEU Score | 0.3213 | 0.2725 |
| METEOR Score | 0.4825 | 0.4612 |

**Images Evaluated:** 20

### Results Analysis

In this 20-image experiment, BLIP achieved higher BLEU and METEOR scores than BLIP + Gemini.

Gemini can improve the fluency and readability of captions, but its wording may differ from the reference captions in the COCO dataset.

These results are preliminary and should not be treated as full-dataset performance.

## Future Improvements

- Evaluate the model on a larger dataset.
- Improve caption accuracy and descriptive quality.
- Experiment with different image captioning architectures.
- Optimize inference speed.
- Improve the web interface.

## Author

AI/ML Project

**Project:** BLIP + Gemini AI Image Captioning System

## License

This project is developed for educational and learning purposes.