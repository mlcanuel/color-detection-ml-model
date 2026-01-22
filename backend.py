from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import json
import os

app = FastAPI()
DATA_FILE = "predictions_log.json"

# Streamlit allow all (for backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prediction from model + metadata
class PredictionEntry(BaseModel):
    filename: str
    name: str
    material: str
    item: str
    model_prediction: str
    cropped_image_base64: str


@app.post("/store")
def store_prediction(entry: PredictionEntry):
    # Receive and store predictions in JSON file
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []
    else:
        data = []

    data.append(entry.model_dump())

    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=4)

    return {"message": "✅ Prediction stored successfully!"}


@app.get("/predictions")
def get_predictions():
    # Return raw JSON data.
    if not os.path.exists(DATA_FILE):
        return []
    with open(DATA_FILE, "r") as f:
        return json.load(f)


@app.get("/table", response_class=HTMLResponse)
def view_table():
    # Readable HTML table view
    if not os.path.exists(DATA_FILE):
        return HTMLResponse("<h2>No prediction data found.</h2>")

    with open(DATA_FILE, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            data = []

    if not data:
        return HTMLResponse("<h2>No predictions logged yet.</h2>")
    # html database table view
    html = """
    <html>
    <head>
        <title>Prediction Log</title>
        <style>
            body { font-family: Arial, sans-serif; padding: 20px; }
            table { border-collapse: collapse; width: 100%; }
            th, td { border: 1px solid #ccc; padding: 8px; text-align: left; }
            th { background-color: #f2f2f2; }
            img { max-width: 100px; border-radius: 8px; }
        </style>
    </head>
    <body>
        <h2>Predictions Table</h2>
        <table>
            <thead>
                <tr>
                    <th>Filename</th>
                    <th>Name</th>
                    <th>Material</th>
                    <th>Item</th>
                    <th>Model Prediction</th>
                    <th>Cropped Image</th>
                </tr>
            </thead>
            <tbody>
    """

    for entry in data:
        html += f"""
        <tr>
            <td>{entry.get("filename", "")}</td>
            <td>{entry.get("name", "")}</td>
            <td>{entry.get("material", "")}</td>
            <td>{entry.get("item", "")}</td>
            <td>{entry.get("model_prediction", "")}</td>
            <td><img src="data:image/png;base64,{entry.get('cropped_image_base64', '')}" alt="Cropped"></td>
        </tr>
        """

    html += """
            </tbody>
        </table>
    </body>
    </html>
    """

    return HTMLResponse(content=html)
