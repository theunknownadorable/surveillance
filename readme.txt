.\env\Scripts\python.exe train_action_model.py --profile fast --data_dir "G:\PostureLearning\videos" --output_dir "G:\PostureLearning\models"

.\env\Scripts\python.exe train_action_model.py --profile good --data_dir "G:\PostureLearning\videos" --output_dir "G:\PostureLearning\models"

.\env\Scripts\python.exe -m streamlit run streamlit_app.py

.\env\Scripts\python.exe -m streamlit run streamlit_camera_app.py

.\env\Scripts\python.exe -m streamlit run streamlit_rtsp_app.py