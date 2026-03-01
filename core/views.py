from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from .forms import ImageUploadForm
from .models import DiseaseRecord
from .ai_detector import LeafDiseaseDetector
import base64
import uuid
from django.core.files.base import ContentFile

def home(request):
    return render(request, 'home.html')

def register(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('home')
    else:
        form = UserCreationForm()
    return render(request, 'register.html', {'form': form})

def user_login(request):
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('home')
    else:
        form = AuthenticationForm()
    return render(request, 'login.html', {'form': form})

def user_logout(request):
    logout(request)
    return redirect('home')

def upload_image(request):
    if request.method == 'POST':
        # Create mutable copies to handle potential Camera data injection
        post_data = request.POST.copy()
        file_data = request.FILES.copy()

        # Check if camera data was submitted
        camera_image = post_data.get('camera_image')
        if camera_image and camera_image.startswith('data:image'):
            try:
                format, imgstr = camera_image.split(';base64,') 
                ext = format.split('/')[-1]
                data = base64.b64decode(imgstr)
                file_name = f"cam_capture_{uuid.uuid4().hex[:8]}.{ext}"
                file_data['image'] = ContentFile(data, name=file_name)
            except Exception as e:
                print(f"Error processing camera image: {e}")

        form = ImageUploadForm(post_data, file_data)
        if form.is_valid():
            record = form.save(commit=False)
            if request.user.is_authenticated:
                record.user = request.user
            else:
                pass # Already nullable via model change
            
            record.save()
            
            try:
                # Read image file for analysis
                # We need to open the file from the saved path to ensure consistency
                with open(record.image.path, "rb") as image_file:
                     base64_image = base64.b64encode(image_file.read()).decode('utf-8')

                detector = LeafDiseaseDetector()
                result = detector.analyze_leaf_image_base64(base64_image)
                
                # Update record with AI results
                if result.get('disease_name'):
                     record.disease_name = result['disease_name']
                else:
                     record.disease_name = "Undetected/Healthy"

                record.confidence_score = result.get('confidence', 0.0)
                record.severity = result.get('severity', 'unknown')
                record.symptoms = result.get('symptoms', [])
                record.possible_causes = result.get('possible_causes', [])
                record.treatment = result.get('treatment', [])
                
                record.save()
                
                # Render result directly instead of redirecting
                return render(request, 'result.html', {'record': record})

            except Exception as e:
                # Handle connection errors or API issues
                print(f"Error during AI analysis: {e}")
                record.disease_name = "Error during analysis"
                record.save()
                return render(request, 'result.html', {'record': record, 'error': str(e)})

    else:
        form = ImageUploadForm()
    return render(request, 'upload.html', {'form': form})

@login_required
def history_page(request):
    records = DiseaseRecord.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'history.html', {'records': records})

def farmer_hub(request):
    return render(request, 'farmer_hub.html')

