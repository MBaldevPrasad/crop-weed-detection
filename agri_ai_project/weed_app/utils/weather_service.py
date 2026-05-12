"""
Weather Service
===============
Fetches real-time weather data from OpenWeatherMap API
Free tier: 1000 calls/day
"""

import requests
from datetime import datetime

# OpenWeatherMap API configuration
# Sign up for free at: https://openweathermap.org/api
# Free tier gives you 1000 API calls per day
API_KEY = 'YOUR_API_KEY_HERE'  # Replace with your actual API key
BASE_URL = 'https://api.openweathermap.org/data/2.5/weather'
FORECAST_URL = 'https://api.openweathermap.org/data/2.5/forecast'


def get_weather_data(location):
    """
    Fetch current weather data for a location
    
    Args:
        location: City name (e.g., "Hyderabad" or "Hyderabad,IN")
    
    Returns:
        dict: Weather data or None if error
    """
    if not location or API_KEY == 'YOUR_API_KEY_HERE':
        # Return dummy data if no API key configured
        return get_dummy_weather_data(location)
    
    try:
        params = {
            'q': location,
            'appid': API_KEY,
            'units': 'metric'  # Celsius
        }
        
        response = requests.get(BASE_URL, params=params, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            
            return {
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'weather_condition': data['weather'][0]['main'],
                'weather_description': data['weather'][0]['description'],
                'wind_speed': data['wind']['speed'],
                'pressure': data['main']['pressure'],
                'visibility': data.get('visibility', 0) / 1000,  # Convert to km
                'sunrise': datetime.fromtimestamp(data['sys']['sunrise']).strftime('%I:%M %p'),
                'sunset': datetime.fromtimestamp(data['sys']['sunset']).strftime('%I:%M %p'),
            }
        else:
            print(f"Weather API error: {response.status_code}")
            return get_dummy_weather_data(location)
            
    except Exception as e:
        print(f"Error fetching weather: {e}")
        return get_dummy_weather_data(location)


def get_weather_forecast(location, days=3):
    """
    Get weather forecast for next few days
    
    Args:
        location: City name
        days: Number of days (max 5 for free tier)
    
    Returns:
        list: Daily forecasts
    """
    if not location or API_KEY == 'YOUR_API_KEY_HERE':
        return get_dummy_forecast(days)
    
    try:
        params = {
            'q': location,
            'appid': API_KEY,
            'units': 'metric',
            'cnt': days * 8  # 8 data points per day (3-hour intervals)
        }
        
        response = requests.get(FORECAST_URL, params=params, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            
            # Process forecast data (simplify to daily)
            daily_forecasts = []
            current_date = None
            daily_temps = []
            daily_conditions = []
            
            for item in data['list']:
                date = datetime.fromtimestamp(item['dt']).date()
                
                if current_date != date:
                    if current_date is not None:
                        # Save previous day's data
                        daily_forecasts.append({
                            'date': current_date.strftime('%b %d'),
                            'temp': round(sum(daily_temps) / len(daily_temps), 1),
                            'condition': max(set(daily_conditions), key=daily_conditions.count),
                        })
                    
                    current_date = date
                    daily_temps = []
                    daily_conditions = []
                
                daily_temps.append(item['main']['temp'])
                daily_conditions.append(item['weather'][0]['main'])
            
            return daily_forecasts[:days]
        else:
            return get_dummy_forecast(days)
            
    except Exception as e:
        print(f"Error fetching forecast: {e}")
        return get_dummy_forecast(days)


def get_best_spraying_time(weather_data, forecast):
    """
    Determine best time for herbicide application
    
    Args:
        weather_data: Current weather dict
        forecast: List of daily forecasts
    
    Returns:
        str: Recommendation for spraying time
    """
    if not weather_data:
        return "Early morning (6-8 AM) on a calm day"
    
    temp = weather_data.get('temperature', 25)
    wind_speed = weather_data.get('wind_speed', 5)
    condition = weather_data.get('weather_condition', 'Clear')
    
    # Check if conditions are suitable
    issues = []
    
    if 'Rain' in condition:
        issues.append("Currently raining - wait for clear weather")
    
    if wind_speed > 15:
        issues.append("Wind speed too high - wait for calmer conditions")
    
    if temp > 35:
        issues.append("Temperature too high - spray early morning or late evening")
    
    # Check forecast for rain
    rain_coming = False
    if forecast:
        for day in forecast[:2]:  # Next 2 days
            if 'Rain' in day.get('condition', ''):
                rain_coming = True
                break
    
    if rain_coming:
        issues.append("Rain expected in next 48 hours - postpone spraying")
    
    # Generate recommendation
    if issues:
        return "⚠️ NOT RECOMMENDED NOW: " + "; ".join(issues)
    else:
        if 6 <= datetime.now().hour <= 10:
            return "✅ GOOD TIME NOW: Early morning, calm conditions, no rain expected"
        elif 16 <= datetime.now().hour <= 19:
            return "✅ GOOD TIME NOW: Evening, calm conditions, no rain expected"
        else:
            return "✅ CONDITIONS GOOD: Best time is early morning (6-8 AM) or evening (5-7 PM) tomorrow"


def adjust_water_for_weather(base_water, weather_data):
    """
    Adjust water requirements based on weather
    
    Args:
        base_water: Base water requirement (liters)
        weather_data: Current weather dict
    
    Returns:
        float: Adjusted water requirement
    """
    if not weather_data:
        return base_water
    
    temp = weather_data.get('temperature', 25)
    humidity = weather_data.get('humidity', 60)
    condition = weather_data.get('weather_condition', 'Clear')
    
    multiplier = 1.0
    
    # Temperature adjustment
    if temp > 35:
        multiplier *= 1.3  # Hot weather
    elif temp > 30:
        multiplier *= 1.15
    elif temp < 20:
        multiplier *= 0.85  # Cool weather
    
    # Humidity adjustment
    if humidity < 40:
        multiplier *= 1.1  # Dry air
    elif humidity > 80:
        multiplier *= 0.9  # Humid air
    
    # Rain adjustment
    if 'Rain' in condition:
        multiplier *= 0.5  # Reduce if raining
    
    return base_water * multiplier


def get_dummy_weather_data(location):
    """
    Return dummy weather data when API key not configured
    Used for testing/demonstration
    """
    return {
        'temperature': 28,
        'humidity': 65,
        'weather_condition': 'Clear',
        'weather_description': 'clear sky',
        'wind_speed': 8,
        'pressure': 1013,
        'visibility': 10,
        'sunrise': '6:15 AM',
        'sunset': '6:30 PM',
    }


def get_dummy_forecast(days=3):
    """Return dummy forecast data"""
    from datetime import date, timedelta
    
    forecasts = []
    conditions = ['Clear', 'Clouds', 'Clear', 'Clear', 'Clouds']
    temps = [29, 27, 28, 30, 26]
    
    for i in range(days):
        forecast_date = date.today() + timedelta(days=i+1)
        forecasts.append({
            'date': forecast_date.strftime('%b %d'),
            'temp': temps[i % len(temps)],
            'condition': conditions[i % len(conditions)],
        })
    
    return forecasts


# Instructions for getting API key
def print_api_setup_instructions():
    """Print instructions for setting up OpenWeatherMap API"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║          OpenWeatherMap API Setup Instructions              ║
╚══════════════════════════════════════════════════════════════╝

Step 1: Sign up for free API key
  → Go to: https://openweathermap.org/api
  → Click "Sign Up" (top right)
  → Choose "Free" plan (1000 calls/day)

Step 2: Get your API key
  → After signup, go to: https://home.openweathermap.org/api_keys
  → Copy your API key

Step 3: Configure this file
  → Open: weed_app/utils/weather_service.py
  → Replace 'YOUR_API_KEY_HERE' with your actual key
  → Save the file

Step 4: Test it
  → Run: python -c "from weed_app.utils.weather_service import get_weather_data; print(get_weather_data('Hyderabad'))"

Note: Until you add a real API key, the system will use dummy weather data.
This allows testing without API setup.
    """)


if __name__ == '__main__':
    # Test the weather service
    if API_KEY == 'YOUR_API_KEY_HERE':
        print_api_setup_instructions()
    else:
        print("Testing weather service...")
        weather = get_weather_data('Hyderabad')
        print(f"\nCurrent weather: {weather}")
        
        forecast = get_weather_forecast('Hyderabad', 3)
        print(f"\n3-day forecast: {forecast}")
        
        spray_time = get_best_spraying_time(weather, forecast)
        print(f"\nBest spraying time: {spray_time}")
