# National Park Visits Prediction

Predicts monthly recreation visits to U.S. national park units.

Data: NPS Visitor Use Statistics (https://irma.nps.gov/Stats/)

## Dataset note
The dataset was first registered in the module forum as UCI Wine Quality. I later
found out it is also hosted on Kaggle, so I changed to the NPS Visitor Use
Statistics dataset. The forum was updated with a new post.

## Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Run the notebook
Open notebooks/nps_visits.ipynb in VS Code and click Run All.

## Run the app
streamlit run app/app.py

Docker: docker build -t nps-visits . and docker run -p 8501:8501 nps-visits

##deployed link
https://hmcztquey6erf8j2fzfwsn.streamlit.app/

