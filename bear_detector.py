import gradio as gr
from fastai.learner import *

learn_inf = load_learner("models/export.pkl")
categories = learn_inf.dls.vocab

def classify_image(image):
    pred, idx, prob = learn_inf.predict(image)
    return dict(zip(categories, map(float, prob)))

examples = ['images/bear.jpg', 'images/bird.jpg']
image = gr.Image(type="pil")
label = gr.Label()

demo = gr.Interface(
    fn=classify_image,
    inputs=image,
    outputs=label,
    examples=examples,
    api_name="predict"
)

demo.launch()