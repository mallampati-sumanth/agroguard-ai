from django import forms
from .models import DiseaseRecord

class ImageUploadForm(forms.ModelForm):
    image = forms.ImageField(required=False)  # Allow empty (handled manually for camera)

    class Meta:
        model = DiseaseRecord
        fields = ['image', 'latitude', 'longitude']
        widgets = {
            'latitude': forms.HiddenInput(),
            'longitude': forms.HiddenInput(),
        }
