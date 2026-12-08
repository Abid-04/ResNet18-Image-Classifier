# ResNet-18 Image Classifier

A Python image classification project using **PyTorch** and a pretrained **ResNet-18 convolutional neural network (CNN)** to identify objects in images.

Upload a photo and the app shows the five most likely ImageNet classes with their confidence scores.

**[▶ Try the live app](https://abid-04-resnet18-image-classifier.streamlit.app)**

## Features

- **Pretrained ResNet-18:** uses pretrained ImageNet weights from Torchvision.
- **Image classification:** identifies objects across 1,000 ImageNet categories.
- **Top-5 predictions:** shows the five most likely classes with confidence percentages and bars.
- **Built-in upload guide:** explains which images work best and what the model can't recognize.
- **Low-confidence hint:** tells the user when the model isn't sure about an image.
- **Automatic preprocessing:** applies the transformations the model expects.
- **GPU acceleration:** the script uses Apple's Metal Performance Shaders (MPS) when available, with a CPU fallback.
- **Result visualization:** the script displays the image with its top prediction using Matplotlib.

## What images work?

The model recognizes **1,000 everyday categories**, including:

- **Animals:** over 100 dog breeds, cats, birds, fish, frogs, insects, snakes
- **Vehicles:** cars, trucks, buses, bikes, boats, planes, trains
- **Food:** pizza, burgers, fruit, vegetables, ice cream, coffee
- **Objects:** phones, laptops, keyboards, furniture, tools, musical instruments
- **Sports gear and places:** balls, rackets, bridges, castles, lakes

For the best results, use a clear, well-lit photo with one main object near the center.

**Limitations:** the model can't recognize people or faces (ImageNet has no "person" category), can't read text, and always picks the closest of its 1,000 categories, even when the object isn't one of them. A low confidence score means the model isn't sure.

**Supported file types:** JPG, JPEG, PNG and WebP.

## Technologies Used

- Python
- PyTorch and Torchvision
- ResNet-18
- Pillow (PIL)
- Matplotlib
- Streamlit

## How It Works

1. Loads a pretrained ResNet-18 model using Torchvision.
2. Selects the MPS device if available, otherwise the CPU (script only; the web app runs on CPU).
3. Loads the input image and converts it to RGB.
4. Preprocesses the image with the transformations that belong to the pretrained weights.
5. Runs inference without calculating gradients.
6. Applies softmax to turn the model's outputs into probabilities.
7. Displays the top five predictions with their confidence percentages.

## Project Structure

```text
ResNet18-Image-Classifier/
├── app.py              # Streamlit web app
├── cnn_ResNet_18.py    # Command-line script
├── images/             # Example images to try
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/Abid-04/ResNet18-Image-Classifier.git
cd ResNet18-Image-Classifier
```

**2. Create a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

**3. Install the dependencies**

```bash
pip install -r requirements.txt
```

`requirements.txt` installs the CPU-only version of PyTorch, which is smaller and works everywhere. On a Mac, MPS acceleration still works with this version.

## Usage

### Option 1: Streamlit web app

```bash
python -m streamlit run app.py
```

Streamlit opens the app in your browser, usually at `http://localhost:8501`.

1. Upload a JPG, JPEG, PNG or WebP image.
2. Click **Classify Image**.
3. View the top five predicted ImageNet classes with their confidence bars.

### Option 2: Python script

```bash
python cnn_ResNet_18.py
```

Update the image path inside the script before running it. The script prints the top five predictions and displays the image with Matplotlib.

**Note:** the pretrained weights (about 45 MB) are downloaded automatically the first time you run either option.

## Example Output

The script prints output in this format:

```text
Device: mps

Top 5 predictions:
<class name>: <confidence>%
<class name>: <confidence>%
<class name>: <confidence>%
<class name>: <confidence>%
<class name>: <confidence>%
```

The labels and scores depend on the input image. On systems without MPS support, the device is `cpu`.

## Deployment

The web app is deployed for free on [Streamlit Community Cloud](https://streamlit.io/cloud) directly from this repository, with `app.py` as the main file. Every push to `main` updates the live app automatically.

The app goes to sleep after 12 hours without visitors. The next visitor can wake it with one click, and it takes about a minute to start.

## Model Information

This project uses the **ResNet-18** architecture, a convolutional neural network with residual connections. The model is loaded with pretrained ImageNet weights and used in evaluation mode for inference.

**No additional training or fine-tuning is performed in this project.**

## Future Improvements

- Classify several images at once.
- Add Grad-CAM heatmaps to show which parts of the image the model focused on.
- Fine-tune ResNet-18 on a custom dataset.

## Author

**Abidurahman Niazi**

Software Engineering Student | Python, Java, AI & ML

[GitHub Profile](https://github.com/Abid-04)
