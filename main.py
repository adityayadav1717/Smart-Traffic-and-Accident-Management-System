import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import sys

print("--- Smart Traffic Management System ---")

try:
    # 1. Loading Data
    print("Step 1: Loading dataset (This may take 10-15 seconds)...")
    df = pd.read_csv('Delhi_3Month_RealisticTraffic.csv')
    
    # 2. Preprocessing
    print("Step 2: Cleaning and processing data...")
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df['hour'] = df['Datetime'].dt.hour
    df['day_of_week'] = df['Datetime'].dt.dayofweek
    
    # Mapping for user input
    available_places = df['Place'].unique()
    places_lower = {p.lower(): p for p in available_places}
    
    place_encoder = LabelEncoder()
    df['Place_Encoded'] = place_encoder.fit_transform(df['Place'])
    
    traffic_mapping = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2}
    df['Traffic_Level_Encoded'] = df['Traffic_Level'].map(traffic_mapping)
    
    # 3. Model Training
    print("Step 3: Training the AI Model... Please wait...")
    X = df[['Place_Encoded', 'hour', 'day_of_week']]
    y = df['Traffic_Level_Encoded']
    model = RandomForestClassifier(n_estimators=30, random_state=42)
    model.fit(X, y)
    
    print("\n[SUCCESS]: Training Complete! System is Ready.")
    
    # 4. User Interaction Loop
    while True:
        print("\n" + "="*40)
        user_input = input("Enter Place Name (e.g., Sarojini Nagar): ").strip().lower()
        
        if user_input in places_lower:
            correct_place_name = places_lower[user_input]
            try:
                hour = int(input("Enter Time (0-23): "))
                day = input("Enter Day (e.g., Monday): ").strip().lower()
                
                days_map = {
                    'monday': 0, 'tuesday': 1, 'wednesday': 2, 'thursday': 3, 
                    'friday': 4, 'saturday': 5, 'sunday': 6
                }
                
                day_num = days_map.get(day, 0)
                
                place_idx = place_encoder.transform([correct_place_name])[0]
                prediction = model.predict([[place_idx, hour, day_num]])[0]
                
                result_map = {0: 'LOW', 1: 'MEDIUM', 2: 'HIGH'}
                print(f"\nPREDICTION: Traffic in {correct_place_name} will be {result_map[prediction]}.")
                
            except ValueError:
                print("\n[Error]: Please enter time as a number (0-23).")
        else:
            print(f"\n[Error]: Location not found. Try 'Sarojini Nagar'.")
            
        cont = input("\nCheck another prediction? (y/n): ")
        if cont.lower() != 'y':
            print("Exiting. Goodbye!")
            break

except Exception as e:
    print(f"\nA System Error Occurred: {e}")