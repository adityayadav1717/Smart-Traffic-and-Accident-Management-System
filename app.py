import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import cv2
from ultralytics import YOLO
import tempfile
import os
import numpy as np
from sort import Sort

# Page Configuration
st.set_page_config(page_title="Traffic And Accident Management System", layout="wide")

# Sidebar Navigation
st.sidebar.title("Main Menu")
app_mode = st.sidebar.selectbox("Select Feature", 
    ["Traffic Congestion Prediction", "Vehicle Detection & Counting", "Helmet Safety Detection"])

# Helper for file paths
BASE_PATH = os.path.dirname(__file__)

# --- FEATURE 1: TRAFFIC CONGESTION PREDICTION ---
if app_mode == "Traffic Congestion Prediction":
    st.title("🚗 Smart Traffic Congestion Predictor")

    @st.cache_resource
    def load_prediction_model():
        csv_path = os.path.join(BASE_PATH, 'Delhi_3Month_RealisticTraffic.csv')
        df = pd.read_csv(csv_path)

        df['Datetime'] = pd.to_datetime(df['Datetime'])
        df['hour'] = df['Datetime'].dt.hour
        df['day_of_week'] = df['Datetime'].dt.dayofweek

        encoder = LabelEncoder()
        df['Place_Encoded'] = encoder.fit_transform(df['Place'])
        mapping = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2}
        df['Traffic_Level_Encoded'] = df['Traffic_Level'].map(mapping)

        X = df[['Place_Encoded', 'hour', 'day_of_week']]
        y = df['Traffic_Level_Encoded']

        model = RandomForestClassifier(n_estimators=30, random_state=42)
        model.fit(X, y)
        return model, encoder, list(df['Place'].unique())

    model, encoder, places = load_prediction_model()

    col1, col2 = st.columns(2)

    with col1:
        loc = st.selectbox("Select Location", sorted(places))
        date_input = st.date_input("Select Date")
        tm = st.slider("Select Time (Hour)", 0, 23, 12)

    with col2:
        # Extract day automatically from selected date
        day_of_week = date_input.weekday()
        # st.info(f"Day Automatically Detected: {date_input.strftime('%A')}")
        predict_btn = st.button("Predict Congestion")

    if predict_btn:
        place_idx = encoder.transform([loc])[0]
        pred = model.predict([[place_idx, tm, day_of_week]])[0]

        status = {0: 'LOW', 1: 'MEDIUM', 2: 'HIGH'}[pred]

        st.success(
            f"Predicted Traffic Level on **{date_input} at {tm}:00** in **{loc}** is: **{status}**"
        )
        

# --- FEATURE 2: VEHICLE DETECTION & COUNTING ---
elif app_mode == "Vehicle Detection & Counting":
    st.title("📹 Vehicle Detection & Counting")

    # Hide file uploader extra text
    hide_uploader_text = """
        <style>
        .stFileUploader div[data-testid="stFileUploaderFileDetails"] {
            display: none;
        }
        </style>
    """
    st.markdown(hide_uploader_text, unsafe_allow_html=True)

    # Load YOLOv8 model
    yolo_model = YOLO("yolov8n.pt")

    uploaded_video = st.file_uploader(
        "Upload Traffic Video",
        type=["mp4", "avi"]
    )

    if uploaded_video:
        # Save temporary video file
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        vf = cv2.VideoCapture(tfile.name)

        st_frame = st.empty()
        count_box = st.empty()

        # SORT tracker initialization
        tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

        unique_ids = set()  # store unique vehicle IDs

        while vf.isOpened():
            ret, frame = vf.read()
            if not ret:
                break

            # YOLO detection for vehicle classes only
            results = yolo_model(frame, classes=[2, 3, 5, 7])  # car, bike, bus, truck
            detections = []

            # Convert YOLO boxes → SORT format
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = float(box.conf[0])
                detections.append([x1, y1, x2, y2, conf])

            if len(detections) > 0:
                detections = np.array(detections)
            else:
                detections = np.empty((0, 5))

            # SORT tracker update
            tracked = tracker.update(detections)

            # Add unique IDs
            for d in tracked:
                track_id = int(d[4])  # ID assigned by tracker
                unique_ids.add(track_id)

            # Display unique count
            count_box.subheader(f"Vehicles Detected: {len(unique_ids)}")

            # Annotate frame with YOLO bounding boxes
            annotated_frame = results[0].plot()

            st_frame.image(
                cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                use_container_width=True
            )

        vf.release()



# --- FEATURE 3: HELMET SAFETY DETECTION ---
elif app_mode == "Helmet Safety Detection":
    st.title("⛑️ Helmet Safety Detection")
    st.write("Detecting Helmet usage. Green = Safety | Red = Violation.")

    @st.cache_resource
    def load_helmet_model():
        # Using the exact name from your VS Code screenshot
        model_path = os.path.join(BASE_PATH, 'helment_detection.pt') 
        return YOLO(model_path)

    h_model = load_helmet_model()
    h_video = st.file_uploader("Upload Video ", type=["mp4", "avi"])

    if h_video:
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(h_video.read())
        vf = cv2.VideoCapture(tfile.name)
        st_frame = st.empty()

        while vf.isOpened():
            ret, frame = vf.read()
            if not ret: break

            results = h_model(frame)
            helmet_count = 0
            no_helmet_count = 0

            for result in results:
                for box in result.boxes:
                    cls = int(box.cls[0]) 
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Class Logic for helmet models:
                    # Usually 0 = Helmet (Green), 1 = No Helmet (Red)
                    if cls == 0:
                        helmet_count += 1
                        color = (0, 255, 0) # Green for Safety
                        label = "Helmet"
                    else:
                        no_helmet_count += 1
                        color = (0, 0, 255) # Red for Violation
                        label = "NO HELMET"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Update the frame in the browser
            st_frame.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 
                           caption=f"Real-time Stats -> Safe: {helmet_count} | Violations: {no_helmet_count}",
                           use_container_width=True)
        vf.release()