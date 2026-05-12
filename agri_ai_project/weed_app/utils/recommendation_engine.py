"""
Recommendation Engine
=====================
Calculates fertilizer, water, herbicide recommendations and yield predictions
based on crop type, weed impact, soil type, and weather conditions.
"""

import math

# Reference data for crops
CROP_DATA = {
    'wheat': {
        'npk_ratio': '20-10-10',
        'base_fertilizer_per_acre': 50,  # kg
        'water_per_acre_daily': 2500,  # liters
        'average_yield_per_acre': 25,  # quintals
        'price_per_quintal': 2500,  # ₹
    },
    'rice': {
        'npk_ratio': '18-12-12',
        'base_fertilizer_per_acre': 60,
        'water_per_acre_daily': 3500,
        'average_yield_per_acre': 30,
        'price_per_quintal': 2200,
    },
    'cotton': {
        'npk_ratio': '15-15-15',
        'base_fertilizer_per_acre': 45,
        'water_per_acre_daily': 2800,
        'average_yield_per_acre': 20,
        'price_per_quintal': 6000,
    },
    'corn': {
        'npk_ratio': '22-10-10',
        'base_fertilizer_per_acre': 55,
        'water_per_acre_daily': 3000,
        'average_yield_per_acre': 28,
        'price_per_quintal': 1800,
    },
    'soybean': {
        'npk_ratio': '10-26-26',
        'base_fertilizer_per_acre': 40,
        'water_per_acre_daily': 2200,
        'average_yield_per_acre': 22,
        'price_per_quintal': 4500,
    },
    'sugarcane': {
        'npk_ratio': '12-12-17',
        'base_fertilizer_per_acre': 70,
        'water_per_acre_daily': 4000,
        'average_yield_per_acre': 350,  # quintals (much higher for sugarcane)
        'price_per_quintal': 350,
    },
    'other': {
        'npk_ratio': '15-15-15',
        'base_fertilizer_per_acre': 50,
        'water_per_acre_daily': 2500,
        'average_yield_per_acre': 20,
        'price_per_quintal': 2000,
    },
}

# Herbicide recommendations for common weeds
HERBICIDE_DATA = {
    'crabgrass': {
        'name': 'Quinclorac 75% DF',
        'dosage_per_acre': 0.3,  # kg or liters
        'cost_per_unit': 800,  # ₹
        'application': 'Post-emergence spray in early morning',
    },
    'carpetweed': {
        'name': 'Atrazine 50% WP',
        'dosage_per_acre': 0.5,
        'cost_per_unit': 450,
        'application': 'Pre-emergence or early post-emergence',
    },
    'eclipta': {
        'name': '2,4-D Amine Salt',
        'dosage_per_acre': 0.8,
        'cost_per_unit': 350,
        'application': 'Post-emergence spray',
    },
    'goosegrass': {
        'name': 'Glyphosate 41% SL',
        'dosage_per_acre': 1.2,
        'cost_per_unit': 400,
        'application': 'Spot treatment before crop planting',
    },
    'morningglory': {
        'name': 'Dicamba 48% SL',
        'dosage_per_acre': 0.4,
        'cost_per_unit': 650,
        'application': 'Early post-emergence',
    },
    'nutsedge': {
        'name': 'Halosulfuron 75% WG',
        'dosage_per_acre': 0.06,
        'cost_per_unit': 2500,
        'application': 'Post-emergence when sedge is actively growing',
    },
    'pricklysida': {
        'name': 'Pendimethalin 30% EC',
        'dosage_per_acre': 1.0,
        'cost_per_unit': 500,
        'application': 'Pre-emergence within 3 days of planting',
    },
    'purslane': {
        'name': 'Metribuzin 70% WP',
        'dosage_per_acre': 0.5,
        'cost_per_unit': 750,
        'application': 'Post-emergence spray',
    },
    'ragweed': {
        'name': 'Imazethapyr 10% SL',
        'dosage_per_acre': 0.3,
        'cost_per_unit': 900,
        'application': 'Post-emergence before flowering',
    },
    'spurredanoda': {
        'name': 'Oxyfluorfen 23.5% EC',
        'dosage_per_acre': 0.4,
        'cost_per_unit': 600,
        'application': 'Pre-emergence or early post-emergence',
    },
}

# Soil water retention factors
SOIL_WATER_FACTOR = {
    'clay': 0.8,      # Retains water well, needs less
    'sandy': 1.3,     # Drains quickly, needs more
    'loamy': 1.0,     # Ideal, baseline
    'silt': 0.9,      # Good retention
    'chalky': 1.2,    # Drains fast
    'peaty': 0.95,    # Good retention
}


def calculate_severity_level(coverage_percentage):
    """Determine severity level based on coverage"""
    if coverage_percentage < 10:
        return 'low', 1
    elif coverage_percentage < 30:
        return 'medium', 2
    elif coverage_percentage < 60:
        return 'high', 3
    else:
        return 'critical', 4


def calculate_damage_score(coverage_percentage, time_noticed, growth_stage):
    """Calculate crop damage score (0-10)"""
    base_score = coverage_percentage / 10  # 0-10 scale
    
    # Time factor (longer = worse)
    time_multiplier = {
        'this_week': 0.8,
        'two_weeks': 1.0,
        'one_month': 1.2,
        'more': 1.5,
    }
    
    # Growth stage factor (earlier = more impact)
    stage_multiplier = {
        'seedling': 1.3,     # Most vulnerable
        'vegetative': 1.1,
        'flowering': 1.0,
        'maturity': 0.8,     # Less impact near harvest
    }
    
    damage = base_score * time_multiplier.get(time_noticed, 1.0) * stage_multiplier.get(growth_stage, 1.0)
    return min(int(round(damage)), 10)  # Cap at 10


def calculate_yield_loss(coverage_percentage, damage_score):
    """Calculate estimated yield loss percentage"""
    # Base loss from coverage
    base_loss = coverage_percentage * 0.6  # 60% correlation
    
    # Adjusted by damage score
    adjusted_loss = base_loss * (damage_score / 10)
    
    return min(adjusted_loss, 80)  # Cap at 80% loss


def get_herbicide_recommendation(weed_name, farm_acres):
    """Get herbicide recommendation for detected weed"""
    weed_key = weed_name.lower().replace(' ', '')
    
    herbicide = HERBICIDE_DATA.get(weed_key, {
        'name': 'Glyphosate 41% SL (General)',
        'dosage_per_acre': 1.0,
        'cost_per_unit': 400,
        'application': 'Post-emergence spray in calm weather',
    })
    
    total_quantity = herbicide['dosage_per_acre'] * farm_acres
    total_cost = total_quantity * herbicide['cost_per_unit']
    
    return {
        'name': herbicide['name'],
        'quantity': round(total_quantity, 2),
        'unit': 'liters' if 'SL' in herbicide['name'] or 'EC' in herbicide['name'] else 'kg',
        'application_time': herbicide['application'],
        'cost': round(total_cost, 2),
    }


def get_fertilizer_recommendation(crop_type, farm_acres, severity_level):
    """Calculate fertilizer requirements"""
    crop = CROP_DATA.get(crop_type, CROP_DATA['other'])
    
    base_quantity = crop['base_fertilizer_per_acre'] * farm_acres
    
    # Increase fertilizer based on weed severity
    severity_multiplier = {'low': 1.0, 'medium': 1.15, 'high': 1.3, 'critical': 1.5}
    adjusted_quantity = base_quantity * severity_multiplier[severity_level]
    
    # Split application
    first_dose = adjusted_quantity * 0.6
    second_dose = adjusted_quantity * 0.4
    
    cost_per_kg = 50  # ₹ per kg (average NPK cost)
    total_cost = adjusted_quantity * cost_per_kg
    
    return {
        'type': f"NPK {crop['npk_ratio']}",
        'total_quantity': round(adjusted_quantity, 2),
        'first_dose': round(first_dose, 2),
        'second_dose': round(second_dose, 2),
        'schedule': f"Apply {round(first_dose, 2)} kg now, then {round(second_dose, 2)} kg after 30 days",
        'cost': round(total_cost, 2),
    }


def get_water_requirements(crop_type, farm_acres, soil_type, weather_condition, temperature):
    """Calculate water requirements"""
    crop = CROP_DATA.get(crop_type, CROP_DATA['other'])
    
    base_daily = crop['water_per_acre_daily'] * farm_acres
    
    # Adjust for soil type
    soil_factor = SOIL_WATER_FACTOR.get(soil_type, 1.0)
    adjusted_daily = base_daily * soil_factor
    
    # Adjust for weather
    if temperature and temperature > 35:
        adjusted_daily *= 1.2  # Hot weather needs more water
    elif temperature and temperature < 20:
        adjusted_daily *= 0.9  # Cool weather needs less
    
    if weather_condition and 'rain' in weather_condition.lower():
        adjusted_daily *= 0.5  # Reduce if raining
    
    weekly = adjusted_daily * 7
    
    return {
        'daily': round(adjusted_daily, 2),
        'weekly': round(weekly, 2),
        'schedule': 'Morning (6-8 AM) and Evening (5-7 PM)' if adjusted_daily > 5000 else 'Morning (6-8 AM)',
    }


def predict_yield(crop_type, farm_acres, yield_loss_percentage):
    """Predict yield with and without treatment"""
    crop = CROP_DATA.get(crop_type, CROP_DATA['other'])
    
    baseline_yield = crop['average_yield_per_acre'] * farm_acres
    
    # Without treatment
    yield_without = baseline_yield * (1 - yield_loss_percentage / 100)
    
    # With treatment (assume 85% recovery)
    recovery_rate = 0.85
    yield_with = baseline_yield * (1 - (yield_loss_percentage * (1 - recovery_rate)) / 100)
    
    potential_recovery = yield_with - yield_without
    
    # Revenue impact
    price_per_quintal = crop['price_per_quintal']
    revenue_impact = potential_recovery * price_per_quintal
    
    return {
        'baseline': round(baseline_yield, 2),
        'without_treatment': round(yield_without, 2),
        'with_treatment': round(yield_with, 2),
        'potential_recovery': round(potential_recovery, 2),
        'revenue_impact': round(revenue_impact, 2),
    }


def generate_action_plan(herbicide, fertilizer, water, severity_level):
    """Generate step-by-step action plan"""
    urgency = "URGENT" if severity_level in ['high', 'critical'] else "Important"
    
    plan = f"""
{urgency} ACTION REQUIRED

Step 1: Apply Herbicide (Day 1)
- Product: {herbicide['name']}
- Quantity: {herbicide['quantity']} {herbicide['unit']}
- Timing: {herbicide['application_time']}
- Weather: Ensure no rain for 24-48 hours after application

Step 2: Apply Fertilizer (Day 3-5)
- Wait 2-3 days after herbicide application
- {fertilizer['schedule']}

Step 3: Maintain Irrigation
- Daily requirement: {water['daily']} liters
- Schedule: {water['schedule']}
- Adjust based on rainfall

Step 4: Monitor Progress
- Re-assess weed condition after 15 days
- Watch for new weed emergence
- Monitor crop health improvement

Step 5: Second Fertilizer Dose (Day 30)
- Apply remaining fertilizer as scheduled
- Continue regular irrigation
"""
    
    return plan.strip()
