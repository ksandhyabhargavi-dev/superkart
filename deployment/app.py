
import joblib
import pandas as pd
import gradio as gr
from huggingface_hub import hf_hub_download

#load model

model_path=hf_hub_download(repo_id="SandhyaBhargavi/superkart_model",filename="superkart_grid_v1.joblib")

model=joblib.load(model_path)

#define function
def  predict_sales(product_weight,product_MRP,Store_Establishment_Year):
     data=pd.DataFrame([{
         "Product_Weight":[product_weight],
         "Product_MRP":[product_MRP],
         "Store_Establishment_Year":[Store_Establishment_Year]
     }])
     prediction=model.predict(data)
     return prediction[0]
interface=gr.Interface(
    fn=predict_sales, 
    inputs=[ gr.Number(label="product weight"),
             gr.Number(label="product MRP"),
             gr.Number(label="Store Establishment Year")],
    outputs="number",
    title="SuperKart Sales Prediction",
    )

interface.launch()
