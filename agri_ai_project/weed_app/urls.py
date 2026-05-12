# weed_app/urls.py

from django.urls import path
from . import views

urlpatterns = [
    # Dashboard routes
    path('dashboard/', views.crop_dashboard, name='crop_dashboard'),
    path('my-dashboard/', views.user_dashboard, name='user_dashboard'),
    
    # Smart navigation - checks if recommendations exist
    path('session/<int:session_id>/', views.view_session, name='view_session'),
    
    # Detection routes
    path('upload/<int:session_id>/', views.upload_image, name='upload_image'),
    
    # Impact analysis and recommendations
    path('impact-analysis/<int:detection_id>/', views.weed_impact_analysis, name='weed_impact_analysis'),
    path('recommendations/<int:impact_id>/', views.generate_recommendations, name='generate_recommendations'),
    
    # View saved recommendations
    path('saved-recommendations/<int:impact_id>/', views.view_saved_recommendations, name='view_saved_recommendations'),
]