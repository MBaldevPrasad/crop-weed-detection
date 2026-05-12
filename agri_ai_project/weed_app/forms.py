from django import forms
from .models import CropSession, WeedImpactAnalysis

class CropSessionForm(forms.ModelForm):
    """Form for creating a new crop analysis session"""
    
    class Meta:
        model = CropSession
        fields = ['crop_type', 'farm_size_acres', 'soil_type', 'location']
        widgets = {
            'crop_type': forms.Select(attrs={'class': 'form-control'}),
            'farm_size_acres': forms.NumberInput(attrs={
                'class': 'form-control',
                'placeholder': 'Enter farm size in acres',
                'step': '0.1',
                'min': '0.1'
            }),
            'soil_type': forms.Select(attrs={'class': 'form-control'}),
            'location': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'e.g., Hyderabad, Telangana (optional)'
            }),
        }
        labels = {
            'crop_type': 'What crop are you growing?',
            'farm_size_acres': 'Farm size (acres)',
            'soil_type': 'Soil type',
            'location': 'Location (for weather data)',
        }


class ImageUploadForm(forms.Form):
    """Form for uploading weed image"""
    
    image = forms.ImageField(
        widget=forms.FileInput(attrs={
            'class': 'form-control',
            'accept': 'image/*'
        }),
        label='Upload Image of Weed'
    )


class WeedImpactForm(forms.ModelForm):
    """Form for collecting weed impact details after detection"""
    
    class Meta:
        model = WeedImpactAnalysis
        fields = ['weed_coverage_percentage', 'crop_growth_stage', 'time_noticed']
        widgets = {
            'weed_coverage_percentage': forms.NumberInput(attrs={
                'class': 'form-control form-range',
                'type': 'range',
                'min': '0',
                'max': '100',
                'step': '5',
                'id': 'coverageRange',
                'oninput': 'document.getElementById("coverageValue").innerText = this.value + "%"'
            }),
            'crop_growth_stage': forms.RadioSelect(attrs={
                'class': 'form-check-input'
            }),
            'time_noticed': forms.RadioSelect(attrs={
                'class': 'form-check-input'
            }),
        }
        labels = {
            'weed_coverage_percentage': 'Estimate weed coverage in your field',
            'crop_growth_stage': 'What is your crop\'s current growth stage?',
            'time_noticed': 'When did you first notice these weeds?',
        }
        help_texts = {
            'weed_coverage_percentage': 'Move the slider to estimate what percentage of your field is affected by weeds',
            'crop_growth_stage': 'Select the stage that best describes your crop right now',
            'time_noticed': 'This helps us determine how quickly the weed is spreading',
        }