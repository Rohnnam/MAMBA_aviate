"""P10.H (DEC-83): the stakeholder web UI. A second app next to the Streamlit dashboard (the engineering view): FastAPI serves one static page and a few read-only JSON view models.

    uvicorn serve.webui.app:app --host 127.0.0.1 --port 8502

copy.py (every sentence), viewmodel.py (reports -> what a screen needs; no HTTP), app.py (the routes; GET only), static/ (HTML, CSS, JavaScript; no build step, no network).
It only reads: the service over HTTP (serve/dashdata.ApiClient), the flight logs and the two audit records. No model, no torch, no Streamlit.
"""
