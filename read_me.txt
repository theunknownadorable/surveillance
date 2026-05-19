.\env\Scripts\python.exe train_action_model.py --profile good --data_dir ".\videos" --output_dir ".\models"

.\env\Scripts\python.exe train_action_model.py --profile good --data_dir ".\videos" --output_dir ".\models"
.\env\Scripts\python.exe train_action_model.py --data_dir ".\videos" --output_dir ".\models"

.\env\Scripts\python.exe -m streamlit run streamlit_camera_app.py

.\env\Scripts\python.exe -m streamlit run streamlit_rtsp_app.py

.\env\Scripts\python.exe -m streamlit run streamlit_app.py