import streamlit as st
import torch
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

st.set_page_config(
    page_title="AI Image Classifier",
    page_icon="🔍"
)

st.title("🔍 AI Image Classifier")
st.write("Upload a photo and ResNet-18 will tell you what it thinks is in it.")

# Guide: what kind of images work
with st.expander("What can I upload?", expanded=True):
    st.markdown(
        """
The model knows **1,000 everyday categories** from the ImageNet dataset, for example:

- 🐶 **Animals:** over 100 dog breeds, cats, birds, fish, frogs, insects, snakes
- 🚗 **Vehicles:** cars, trucks, buses, bikes, boats, planes, trains
- 🍕 **Food:** pizza, burgers, fruit, vegetables, ice cream, coffee
- 💻 **Objects:** phones, laptops, keyboards, furniture, tools, musical instruments
- ⚽ **Sports gear and places:** balls, rackets, bridges, castles, lakes

**For the best results:**
- Use a photo with **one main object**, roughly in the center.
- Make sure the object is **clear and well lit**, not tiny or blurry.
- Real photos work better than drawings, cartoons or screenshots.

**What it can't do:**
- It can't recognize **people or faces** (ImageNet has no "person" category).
- It can't read **text** or describe whole scenes.
- If your object isn't one of the 1,000 categories, it will still pick the closest match, so low percentages mean "not sure".

**File types:** JPG, JPEG, PNG or WebP.
        """
    )

# Load the pretrained model only once
@st.cache_resource
def load_model():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    return model, weights

model, weights = load_model()

# uploading the image from here
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded image", width="stretch")

    if st.button("Classify Image"):
        # transform the image for resnet_18
        preprocess = weights.transforms()
        input_tensor = preprocess(image).unsqueeze(0)

        # Run the model
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output[0], dim=0)

        # Find the 5 highest-scoring classes
        scores, indices = torch.topk(probabilities, 5)

        st.subheader("Top 5 Predictions")

        for score, index in zip(scores, indices):
            label = weights.meta["categories"][index.item()]
            confidence = score.item()

            st.write(f"**{label}** — {confidence:.2%}")
            st.progress(confidence)

        if scores[0].item() < 0.3:
            st.info(
                "The model isn't very sure about this one. Try a clearer photo "
                "with one main object, or check the list of things it can recognize above."
            )
