#!/bin/bash

# Start FastAPI in the background on port 8000
uvicorn scr.fast_api:app --host 0.0.0.0 --port 8000 &

# Start Streamlit in the foreground on port 8501
streamlit run scr/app1.py --server.port=8501 --server.address=0.0.0.0
