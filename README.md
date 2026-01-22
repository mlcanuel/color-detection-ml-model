# CPSC581 Mini Project
## Mark Canuel
### Color Classifier Model

This mini project focuses on training a model to predict all colours from user-uploaded images.
The program uses a json log file with a backend and locally hosted app.

"pip install -r requirements.txt" to install all necessary libraries


Program usage:

The user uploads a photo, crops it, enters metadata. The model is trained
to make predictions on the image alone. Once metadata is entered, user can 
continue to prediction. The model's prediction, metadata and a small image 
of the cropped image is viewable in the backend (link available from the app, or here:
http://127.0.0.1:8000/table), when backend is running. App is viewable/running from:
http://localhost:8501 and the link for both app and backend are shown in python terminal when started.

Running the app/backend:

Run backend FIRST in one terminal, app on a second terminal, eg:

terminal 1: uvicorn backend:app --reload

terminal 2: streamlit run app.py

Running the train_model.py (not necessary for app/backend usage):

Run train_model.py file. Reads from final_data.csv included in project files.
All project files are in the same directory for ease of use. Note that it may take quite
a while to run as I used GridSearchCV which runs numerous parameters on the model to see which performs the best.
I added the best parameters found in the comments for each parameter respectively.