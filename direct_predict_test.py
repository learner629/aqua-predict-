"""
Direct prediction test that bypasses CSRF by making a direct request to the model
"""
import sys
sys.path.append('.')

from app import model
import numpy as np

# Test data: date=2024-03-15, location=Adelaide, weather conditions
test_input = [
    24,      # location (Adelaide)
    12,      # minTemp
    28,      # maxTemp  
    0,       # rainfall
    6,       # evaporation
    9,       # sunshine
    0,       # windGustDir (E)
    35,      # windGustSpeed
    0,       # winddDir9am (E)
    0,       # winddDir3pm (E)
    20,      # windSpeed9am
    25,      # windSpeed3pm
    65,      # humidity9am
    45,      # humidity3pm
    1012,    # pressure9am
    1010,    # pressure3pm
    2,       # cloud9am
    4,       # cloud3pm
    16,      # temp9am
    26,      # temp3pm
    0,       # rainToday (No)
    3,       # month (March)
    15       # day
]

print("Testing prediction with the following conditions:")
print(f"Date: March 15, 2024")
print(f"Location: Adelaide")  
print(f"Min Temp: 12°C, Max Temp: 28°C")
print(f"Rainfall: 0mm, Rain Today: No")
print(f"Humidity: 65% (9am), 45% (3pm)")
print(f"Pressure: 1012 hPa (9am), 1010 hPa (3pm)")
print(f"Wind Speed: 20 km/h (9am), 25 km/h (3pm)")
print(f"Cloud Cover: 2 oktas (9am), 4 oktas (3pm)")
print(f"Sunshine: 9 hours")
print("\nMaking prediction...")

try:
    prediction = model.predict([test_input])
    result = prediction[0]
    
    print("\n" + "="*50)
    if result == 0:
        print("🌞 PREDICTION: NO RAIN (Sunny)")
        print("="*50)
        print("\nThe weather conditions suggest it will NOT rain tomorrow.")
    else:
        print("🌧️  PREDICTION: RAIN")
        print("="*50)
        print("\nThe weather conditions suggest it WILL rain tomorrow.")
    
    print(f"\nPrediction value: {result}")
    print("Model used: Logistic Regression")
    
except Exception as e:
    print(f"\n❌ Error making prediction: {e}")
    import traceback
    traceback.print_exc()
