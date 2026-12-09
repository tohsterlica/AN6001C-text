import joblib
import gradio as gr # for interface purpose
model = joblib.load("/content/model.pkl")
cv = joblib.load("/content/cv.pkl")
def predict(q):
  q = cv.transform([q])
  pred = model.predict(q)[0]
  return pred
iface = gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(server_name="0.0.0.0")
