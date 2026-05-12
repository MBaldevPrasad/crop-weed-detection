# weed_app/views.py

from django.shortcuts import render, redirect, get_object_or_404
from .forms import ImageUploadForm, CropSessionForm, WeedImpactForm
from .models import CropSession, DetectionResult, WeedImpactAnalysis, WeatherData, RecommendationPlan
import os
from django.conf import settings
from django.contrib.auth.decorators import login_required
from weed_app.utils.preprocessing import save_preprocessed_image, remove_background
from weed_app.utils.feature_extraction import extract_features
from weed_app.utils.predictor import predict_class
from weed_app.utils.predict_deep import predict_deep
from weed_app.utils.yolo_detector import run_yolo_detection
from weed_app.utils.recommendation_engine import (
    calculate_severity_level, calculate_damage_score, calculate_yield_loss,
    get_herbicide_recommendation, get_fertilizer_recommendation,
    get_water_requirements, predict_yield, generate_action_plan
)
from weed_app.utils.weather_service import get_weather_data, get_weather_forecast, get_best_spraying_time
from collections import Counter
from django.db.models import Sum, Count

MEDIA_URL = settings.MEDIA_URL


@login_required
def user_dashboard(request):
    """Personal dashboard showing user's all activity, sessions, and statistics"""
    crop_sessions = CropSession.objects.filter(user=request.user).prefetch_related('detections')
    
    total_sessions = crop_sessions.count()
    total_detections = DetectionResult.objects.filter(crop_session__user=request.user).count()
    unique_crops = crop_sessions.values('crop_type').distinct().count()
    total_acres = crop_sessions.aggregate(Sum('farm_size_acres'))['farm_size_acres__sum'] or 0
    
    # Add status for each session (completed or not)
    sessions_with_status = []
    for session in crop_sessions:
        # Check if this session has completed recommendations
        latest_detection = session.detections.first()
        has_recommendations = False
        
        if latest_detection:
            try:
                impact = latest_detection.impact_analysis
                has_recommendations = hasattr(impact, 'recommendations')
            except:
                has_recommendations = False
        
        sessions_with_status.append({
            'session': session,
            'has_recommendations': has_recommendations,
            'latest_detection': latest_detection,
        })
    
    context = {
        'crop_sessions': crop_sessions,
        'sessions_with_status': sessions_with_status,
        'total_sessions': total_sessions,
        'total_detections': total_detections,
        'unique_crops': unique_crops,
        'total_acres': round(total_acres, 2),
    }
    return render(request, 'user_dashboard.html', context)


@login_required
def crop_dashboard(request):
    """Dashboard view where users input crop and farm information"""
    if request.method == 'POST':
        form = CropSessionForm(request.POST)
        if form.is_valid():
            crop_session = form.save(commit=False)
            crop_session.user = request.user
            crop_session.save()
            return redirect('upload_image', session_id=crop_session.id)
    else:
        form = CropSessionForm()
    
    # Show user's previous sessions with status
    all_sessions = CropSession.objects.filter(user=request.user)[:5]
    previous_sessions = []
    
    for session in all_sessions:
        latest_detection = session.detections.first()
        has_recommendations = False
        
        if latest_detection:
            try:
                impact = latest_detection.impact_analysis
                has_recommendations = hasattr(impact, 'recommendations')
            except:
                has_recommendations = False
        
        previous_sessions.append({
            'session': session,
            'has_recommendations': has_recommendations,
        })
    
    context = {
        'form': form,
        'previous_sessions': previous_sessions,
    }
    return render(request, 'dashboard.html', context)


@login_required
def view_session(request, session_id):
    """
    Smart navigation: View session - either show saved recommendations or continue uploading
    """
    session = get_object_or_404(CropSession, id=session_id, user=request.user)
    
    # Check if this session has completed recommendations
    latest_detection = session.detections.first()
    
    if latest_detection:
        try:
            impact = latest_detection.impact_analysis
            if hasattr(impact, 'recommendations'):
                # Recommendations exist - show them
                return redirect('view_saved_recommendations', impact_id=impact.id)
        except:
            pass
    
    # No recommendations yet - continue to upload
    return redirect('upload_image', session_id=session_id)


@login_required
def upload_image(request, session_id):
    """Image upload view linked to a crop session"""
    crop_session = get_object_or_404(CropSession, id=session_id, user=request.user)
    
    context = {
        'crop_session': crop_session,
    }
    
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image_file = form.cleaned_data['image']
            upload_dir = os.path.join(settings.MEDIA_ROOT, 'uploaded_images')
            os.makedirs(upload_dir, exist_ok=True)

            original_path = os.path.join(upload_dir, image_file.name)
            with open(original_path, 'wb+') as f:
                for chunk in image_file.chunks():
                    f.write(chunk)

            # Preprocessing
            gray_path = original_path.replace('.jpg', '_gray.jpg').replace('.png', '_gray.png')
            bg_path = original_path.replace('.jpg', '_bg.jpg').replace('.png', '_bg.png')

            save_preprocessed_image(original_path, gray_path)
            remove_background(original_path, bg_path)

            # Extract features
            features = extract_features(bg_path)
            
            # Model paths
            models_dir = os.path.join(settings.BASE_DIR, 'weed_app', 'models')
            
            # Predictions
            predictions = {}
            prediction_indices = []
            
            # Random Forest
            rf_path = os.path.join(models_dir, 'rf_model.pkl')
            if os.path.exists(rf_path):
                rf_pred, rf_prob = predict_class(rf_path, features)
                predictions['Random Forest'] = rf_pred
                prediction_indices.append(rf_pred)
            
            # SVM
            svm_path = os.path.join(models_dir, 'svm_model.pkl')
            if os.path.exists(svm_path):
                svm_pred, svm_prob = predict_class(svm_path, features)
                predictions['SVM'] = svm_pred
                prediction_indices.append(svm_pred)
            
            # ANN
            ann_path = os.path.join(models_dir, 'ann_model.pkl')
            if os.path.exists(ann_path):
                ann_pred, ann_prob = predict_class(ann_path, features)
                predictions['ANN'] = ann_pred
                prediction_indices.append(ann_pred)

            # Deep model
            deep_path = os.path.join(models_dir, 'deep_rf.pkl')
            if os.path.exists(deep_path):
                deep_pred_idx, deep_pred_name, deep_prob = predict_deep(deep_path, bg_path)
                prediction_indices.append(deep_pred_idx)

            # Voting
            if prediction_indices:
                vote_counts = Counter(prediction_indices)
                final_pred_idx = vote_counts.most_common(1)[0][0]
                votes_for_winner = vote_counts[final_pred_idx]
                confidence = (votes_for_winner / len(prediction_indices)) * 100
                
                # Get class name
                import pickle
                if os.path.exists(deep_path):
                    with open(deep_path, 'rb') as f:
                        model_data = pickle.load(f)
                    if isinstance(model_data, dict) and 'class_names' in model_data:
                        class_names = model_data['class_names']
                        final_pred = class_names[final_pred_idx]
                    else:
                        final_pred = f"Weed Type {final_pred_idx}"
                else:
                    final_pred = f"Weed Type {final_pred_idx}"
            else:
                final_pred = "Unknown"
                confidence = 0

            # YOLO (optional)
            try:
                yolo_output_rel_path = run_yolo_detection(original_path)
                yolo_output_link = str(yolo_output_rel_path).replace(str(settings.BASE_DIR), '').replace("\\", "/")
            except:
                yolo_output_link = None

            # Save detection result
            detection_result = DetectionResult.objects.create(
                crop_session=crop_session,
                original_image=f"uploaded_images/{os.path.basename(original_path)}",
                gray_image=f"uploaded_images/{os.path.basename(gray_path)}",
                svm_prediction=predictions.get('SVM', ''),
                rf_prediction=predictions.get('Random Forest', ''),
                knn_prediction=predictions.get('KNN', ''),
                nb_prediction=predictions.get('Naive Bayes', ''),
                deep_prediction=final_pred,
                final_prediction=final_pred,
                yolo_output_path=yolo_output_link if yolo_output_link else '',
            )

            # Redirect to impact analysis form
            return redirect('weed_impact_analysis', detection_id=detection_result.id)
    else:
        form = ImageUploadForm()
        context['form'] = form

    return render(request, 'upload_image.html', context)


@login_required
def weed_impact_analysis(request, detection_id):
    """Collect weed impact information from user"""
    detection = get_object_or_404(DetectionResult, id=detection_id, crop_session__user=request.user)
    
    if request.method == 'POST':
        form = WeedImpactForm(request.POST)
        if form.is_valid():
            impact = form.save(commit=False)
            impact.detection = detection
            
            # Calculate severity and damage
            severity_level, severity_numeric = calculate_severity_level(impact.weed_coverage_percentage)
            impact.severity_level = severity_level
            
            damage_score = calculate_damage_score(
                impact.weed_coverage_percentage,
                impact.time_noticed,
                impact.crop_growth_stage
            )
            impact.crop_damage_score = damage_score
            
            yield_loss = calculate_yield_loss(impact.weed_coverage_percentage, damage_score)
            impact.estimated_yield_loss_percentage = yield_loss
            
            # Set urgency
            if severity_level in ['high', 'critical']:
                impact.urgency_level = 'urgent'
            elif severity_level == 'medium':
                impact.urgency_level = 'important'
            else:
                impact.urgency_level = 'normal'
            
            impact.save()
            
            # Generate recommendations
            return redirect('generate_recommendations', impact_id=impact.id)
    else:
        form = WeedImpactForm()
    
    context = {
        'detection': detection,
        'form': form,
        'crop_session': detection.crop_session,
    }
    return render(request, 'weed_impact_form.html', context)


@login_required
def generate_recommendations(request, impact_id):
    """Generate comprehensive recommendations based on impact analysis"""
    impact = get_object_or_404(WeedImpactAnalysis, id=impact_id, detection__crop_session__user=request.user)
    
    crop_session = impact.detection.crop_session
    weed_name = impact.detection.final_prediction
    
    # Fetch weather data
    weather = get_weather_data(crop_session.location if crop_session.location else 'Hyderabad')
    forecast = get_weather_forecast(crop_session.location if crop_session.location else 'Hyderabad', 3)
    
    # Save weather data
    weather_record = WeatherData.objects.create(
        crop_session=crop_session,
        temperature=weather.get('temperature', 28),
        humidity=weather.get('humidity', 65),
        rainfall_prediction=f"Next 3 days: {', '.join([f['condition'] for f in forecast])}",
        weather_condition=weather.get('weather_condition', 'Clear'),
        wind_speed=weather.get('wind_speed', 5),
        best_spraying_time=get_best_spraying_time(weather, forecast),
    )
    
    # Generate all recommendations
    herbicide = get_herbicide_recommendation(weed_name, crop_session.farm_size_acres)
    fertilizer = get_fertilizer_recommendation(crop_session.crop_type, crop_session.farm_size_acres, impact.severity_level)
    water = get_water_requirements(crop_session.crop_type, crop_session.farm_size_acres, crop_session.soil_type, 
                                   weather.get('weather_condition'), weather.get('temperature'))
    yield_pred = predict_yield(crop_session.crop_type, crop_session.farm_size_acres, impact.estimated_yield_loss_percentage)
    action_plan = generate_action_plan(herbicide, fertilizer, water, impact.severity_level)
    
    # Save recommendations
    recommendation = RecommendationPlan.objects.create(
        impact_analysis=impact,
        herbicide_name=herbicide['name'],
        herbicide_quantity=herbicide['quantity'],
        herbicide_application_time=herbicide['application_time'],
        herbicide_cost_estimate=herbicide['cost'],
        fertilizer_type=fertilizer['type'],
        fertilizer_quantity=fertilizer['total_quantity'],
        fertilizer_application_schedule=fertilizer['schedule'],
        fertilizer_cost_estimate=fertilizer['cost'],
        water_daily_liters=water['daily'],
        water_weekly_liters=water['weekly'],
        irrigation_schedule=water['schedule'],
        baseline_yield_quintals=yield_pred['baseline'],
        predicted_yield_without_treatment=yield_pred['without_treatment'],
        predicted_yield_with_treatment=yield_pred['with_treatment'],
        potential_recovery_quintals=yield_pred['potential_recovery'],
        revenue_impact=yield_pred['revenue_impact'],
        action_plan=action_plan,
    )
    
    # Display recommendations dashboard
    context = {
        'crop_session': crop_session,
        'detection': impact.detection,
        'impact': impact,
        'weather': weather,
        'weather_record': weather_record,
        'forecast': forecast,
        'herbicide': herbicide,
        'fertilizer': fertilizer,
        'water': water,
        'yield_pred': yield_pred,
        'action_plan': action_plan,
        'recommendation': recommendation,
    }
    
    return render(request, 'recommendations_dashboard.html', context)


@login_required
def view_saved_recommendations(request, impact_id):
    """View previously saved recommendations"""
    impact = get_object_or_404(WeedImpactAnalysis, id=impact_id, detection__crop_session__user=request.user)
    
    # Get saved recommendation
    recommendation = impact.recommendations
    crop_session = impact.detection.crop_session
    
    # Get weather data (latest for this session)
    weather_record = crop_session.weather_data.first()
    
    # Reconstruct data for template
    herbicide = {
        'name': recommendation.herbicide_name,
        'quantity': recommendation.herbicide_quantity,
        'application_time': recommendation.herbicide_application_time,
        'cost': recommendation.herbicide_cost_estimate,
    }
    
    fertilizer = {
        'type': recommendation.fertilizer_type,
        'total_quantity': recommendation.fertilizer_quantity,
        'schedule': recommendation.fertilizer_application_schedule,
        'cost': recommendation.fertilizer_cost_estimate,
    }
    
    water = {
        'daily': recommendation.water_daily_liters,
        'weekly': recommendation.water_weekly_liters,
        'schedule': recommendation.irrigation_schedule,
    }
    
    yield_pred = {
        'baseline': recommendation.baseline_yield_quintals,
        'without_treatment': recommendation.predicted_yield_without_treatment,
        'with_treatment': recommendation.predicted_yield_with_treatment,
        'potential_recovery': recommendation.potential_recovery_quintals,
        'revenue_impact': recommendation.revenue_impact,
    }
    
    # Get weather and forecast (use saved or fetch fresh)
    if weather_record:
        weather = {
            'temperature': weather_record.temperature,
            'humidity': weather_record.humidity,
            'weather_condition': weather_record.weather_condition,
            'wind_speed': weather_record.wind_speed,
        }
        forecast = []  # Can add forecast saving if needed
    else:
        weather = get_weather_data(crop_session.location if crop_session.location else 'Hyderabad')
        forecast = get_weather_forecast(crop_session.location if crop_session.location else 'Hyderabad', 3)
    
    context = {
        'crop_session': crop_session,
        'detection': impact.detection,
        'impact': impact,
        'weather': weather,
        'weather_record': weather_record if weather_record else None,
        'forecast': forecast,
        'herbicide': herbicide,
        'fertilizer': fertilizer,
        'water': water,
        'yield_pred': yield_pred,
        'action_plan': recommendation.action_plan,
        'recommendation': recommendation,
    }
    
    return render(request, 'recommendations_dashboard.html', context)