from django.db import models
from django.contrib.auth.models import User

class DiseaseRecord(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    image = models.ImageField(upload_to='leaf_images/')
    disease_name = models.CharField(max_length=100, null=True, blank=True)
    confidence_score = models.FloatField(default=0.0)
    severity = models.CharField(max_length=50, default='unknown')
    
    # Store lists as JSON
    symptoms = models.JSONField(default=list)
    possible_causes = models.JSONField(default=list)
    treatment = models.JSONField(default=list)
    
    # Geolocation for mapping disease spread
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)
    location_name = models.CharField(max_length=200, null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - {self.disease_name} - {self.created_at}"

class ModelInfo(models.Model):
    version = models.CharField(max_length=50)
    accuracy = models.FloatField()
    uploaded_date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.version
