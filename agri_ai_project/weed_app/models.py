from django.db import models
from django.contrib.auth.models import User

class CropSession(models.Model):
    """Store crop and farm information for each analysis session"""
    
    CROP_CHOICES = [
        ('wheat', 'Wheat'),
        ('rice', 'Rice'),
        ('cotton', 'Cotton'),
        ('corn', 'Corn'),
        ('soybean', 'Soybean'),
        ('sugarcane', 'Sugarcane'),
        ('other', 'Other'),
    ]
    
    SOIL_CHOICES = [
        ('clay', 'Clay'),
        ('sandy', 'Sandy'),
        ('loamy', 'Loamy'),
        ('silt', 'Silt'),
        ('chalky', 'Chalky'),
        ('peaty', 'Peaty'),
    ]
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    crop_type = models.CharField(max_length=50, choices=CROP_CHOICES)
    farm_size_acres = models.FloatField(help_text="Farm size in acres")
    soil_type = models.CharField(max_length=50, choices=SOIL_CHOICES)
    location = models.CharField(max_length=200, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.user.username} - {self.get_crop_type_display()} - {self.farm_size_acres} acres"


class DetectionResult(models.Model):
    """Store weed detection results"""
    
    crop_session = models.ForeignKey(CropSession, on_delete=models.CASCADE, related_name='detections')
    original_image = models.CharField(max_length=500)
    gray_image = models.CharField(max_length=500, blank=True, null=True)
    
    # Model predictions
    svm_prediction = models.CharField(max_length=100, blank=True, null=True)
    rf_prediction = models.CharField(max_length=100, blank=True, null=True)
    knn_prediction = models.CharField(max_length=100, blank=True, null=True)
    nb_prediction = models.CharField(max_length=100, blank=True, null=True)
    deep_prediction = models.CharField(max_length=100, blank=True, null=True)
    
    final_prediction = models.CharField(max_length=100)
    confidence = models.FloatField(default=0.0, help_text="Prediction confidence percentage")
    
    yolo_output_path = models.CharField(max_length=500, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.final_prediction} - {self.confidence}% confidence"


class WeedImpactAnalysis(models.Model):
    """Analyze weed impact on crop based on user inputs"""
    
    SEVERITY_CHOICES = [
        ('low', 'Low - Less than 10% coverage'),
        ('medium', 'Medium - 10-30% coverage'),
        ('high', 'High - 30-60% coverage'),
        ('critical', 'Critical - More than 60% coverage'),
    ]
    
    GROWTH_STAGE_CHOICES = [
        ('seedling', 'Seedling'),
        ('vegetative', 'Vegetative'),
        ('flowering', 'Flowering'),
        ('maturity', 'Maturity'),
    ]
    
    TIME_NOTICED_CHOICES = [
        ('this_week', 'This week'),
        ('two_weeks', '2 weeks ago'),
        ('one_month', '1 month ago'),
        ('more', 'More than 1 month'),
    ]
    
    detection = models.OneToOneField(DetectionResult, on_delete=models.CASCADE, related_name='impact_analysis')
    
    # User inputs
    weed_coverage_percentage = models.FloatField(help_text="Estimated weed coverage (0-100%)")
    crop_growth_stage = models.CharField(max_length=50, choices=GROWTH_STAGE_CHOICES)
    time_noticed = models.CharField(max_length=50, choices=TIME_NOTICED_CHOICES)
    
    # Calculated values
    severity_level = models.CharField(max_length=50, choices=SEVERITY_CHOICES)
    crop_damage_score = models.IntegerField(help_text="Damage score out of 10")
    estimated_yield_loss_percentage = models.FloatField(help_text="Estimated yield loss without treatment")
    urgency_level = models.CharField(max_length=50, default='medium')
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.detection.final_prediction} - {self.severity_level} severity"


class WeatherData(models.Model):
    """Store weather information for the session location"""
    
    crop_session = models.ForeignKey(CropSession, on_delete=models.CASCADE, related_name='weather_data')
    
    temperature = models.FloatField(help_text="Temperature in Celsius")
    humidity = models.FloatField(help_text="Humidity percentage")
    rainfall_prediction = models.CharField(max_length=200, blank=True, null=True)
    weather_condition = models.CharField(max_length=100)  # Sunny, Rainy, Cloudy, etc.
    wind_speed = models.FloatField(default=0.0)
    
    best_spraying_time = models.CharField(max_length=200, blank=True, null=True)
    fetched_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.weather_condition} - {self.temperature}°C"


class RecommendationPlan(models.Model):
    """Store comprehensive treatment recommendations"""
    
    impact_analysis = models.OneToOneField(WeedImpactAnalysis, on_delete=models.CASCADE, related_name='recommendations')
    
    # Herbicide recommendations
    herbicide_name = models.CharField(max_length=200)
    herbicide_quantity = models.FloatField(help_text="Quantity in liters/kg")
    herbicide_application_time = models.CharField(max_length=200)
    herbicide_cost_estimate = models.FloatField(default=0.0)
    
    # Fertilizer recommendations
    fertilizer_type = models.CharField(max_length=200)
    fertilizer_quantity = models.FloatField(help_text="Quantity in kg")
    fertilizer_application_schedule = models.TextField()
    fertilizer_cost_estimate = models.FloatField(default=0.0)
    
    # Water requirements
    water_daily_liters = models.FloatField(help_text="Daily water requirement in liters")
    water_weekly_liters = models.FloatField(help_text="Weekly water requirement in liters")
    irrigation_schedule = models.TextField()
    
    # Yield predictions
    baseline_yield_quintals = models.FloatField(help_text="Expected yield without weeds")
    predicted_yield_without_treatment = models.FloatField(help_text="Yield if no treatment applied")
    predicted_yield_with_treatment = models.FloatField(help_text="Yield after treatment")
    potential_recovery_quintals = models.FloatField(help_text="Potential gain from treatment")
    revenue_impact = models.FloatField(default=0.0, help_text="Revenue impact in currency")
    
    # Action plan
    action_plan = models.TextField(help_text="Step-by-step action plan")
    priority_actions = models.TextField(blank=True, null=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"Recommendations for {self.impact_analysis.detection.final_prediction}"


class HerbicideDatabase(models.Model):
    """Database of herbicides for different weeds"""
    
    weed_name = models.CharField(max_length=100)
    herbicide_name = models.CharField(max_length=200)
    active_ingredient = models.CharField(max_length=200, blank=True, null=True)
    recommended_dosage = models.CharField(max_length=200)
    application_method = models.TextField()
    safety_period_days = models.IntegerField(default=0)
    estimated_cost_per_liter = models.FloatField(default=0.0)
    
    class Meta:
        unique_together = ['weed_name', 'herbicide_name']
    
    def __str__(self):
        return f"{self.herbicide_name} for {self.weed_name}"


class CropNutrientRequirement(models.Model):
    """NPK and other nutrient requirements for different crops"""
    
    crop_type = models.CharField(max_length=50, unique=True)
    npk_ratio = models.CharField(max_length=50, help_text="e.g., 20-10-10")
    base_quantity_per_acre = models.FloatField(help_text="Base fertilizer quantity in kg per acre")
    additional_per_severity = models.FloatField(default=0.0, help_text="Additional kg per severity level")
    
    # Water requirements
    water_requirement_per_acre_daily = models.FloatField(help_text="Liters per acre per day")
    
    # Yield data
    average_yield_per_acre = models.FloatField(help_text="Average yield in quintals per acre")
    
    def __str__(self):
        return f"{self.crop_type} - NPK {self.npk_ratio}"