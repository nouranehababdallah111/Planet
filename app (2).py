from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

BUILDERS = {"efficientnet_b0": models.efficientnet_b0, "mobilenet_v2": models.mobilenet_v2}
HERE = Path(__file__).parent


@st.cache_resource
def load_model(arch):
    ckpt = torch.load(HERE / f"{arch}.pth", map_location="cpu", weights_only=True)
    model = BUILDERS[arch](weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


st.set_page_config(page_title="Leaf Disease Classifier", page_icon="🌿")
st.title("🌿 Tomato & Potato Leaf Disease Classifier")

name = st.sidebar.text_input("Your name")
if name:
    st.caption(f"Made by {name}")

available = [a for a in BUILDERS if (HERE / f"{a}.pth").exists()]
if not available:
    st.error("Put efficientnet_b0.pth and/or mobilenet_v2.pth next to app.py")
    st.stop()

arch = st.sidebar.selectbox("Model", available)
model, ckpt = load_model(arch)
st.sidebar.metric("Test accuracy", f"{ckpt['test_accuracy']:.2%}")

file = st.file_uploader("Upload a tomato or potato leaf image", type=["jpg", "jpeg", "png"])
if file:
    image = Image.open(file).convert("RGB")
    st.image(image, width=300)

    transform = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    with torch.no_grad():
        probs = model(transform(image).unsqueeze(0)).softmax(1)[0]

    top_p, top_i = probs.topk(3)
    labels = [ckpt["classes"][i].replace("___", " - ").replace("_", " ") for i in top_i.tolist()]

    st.subheader(f"Prediction: {labels[0]} ({top_p[0].item():.1%})")
    for label, p in zip(labels, top_p.tolist()):
        st.progress(p, text=f"{label}: {p:.1%}")
