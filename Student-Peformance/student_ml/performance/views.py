from os import path
import joblib
import numpy as np
import pandas as pd
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from django.http import JsonResponse
from django.shortcuts import render

_model = None

def get_model():
    global _model
    if _model is None:
        model_path = path.join(path.dirname(__file__), 'model.pkl')
        if not path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. Please train the model first.")
        _model = joblib.load(model_path)
    return _model


@api_view(['POST'])
def predict_performance(request):
    try:
        data = request.data

        # ----------- VALIDATION (REAL WORLD) -----------

        hours_studied = data['hours_studied']
        sleep_hours = data['sleep_hours']
        previous_scores = data['previous_scores']
        sample_papers = data['sample_papers']
        extracurricular = data['extracurricular']

        if hours_studied < 1 or hours_studied > 12:
            return Response(
                {'error': 'Hours studied must be between 1 and 12 hours per day. Studying 24 hours is unrealistic.'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if sleep_hours < 4 or sleep_hours > 10:
            return Response(
                {'error': 'Sleep hours must be between 4 and 10 hours. 0 hours of sleep is unhealthy.'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if previous_scores < 0 or previous_scores > 100:
            return Response(
                {'error': 'Previous scores must be between 0 and 100.'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if sample_papers < 0 or sample_papers > 20:
            return Response(
                {'error': 'Sample papers must be between 0 and 20.'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if not isinstance(extracurricular, bool):
            return Response(
                {'error': 'Extracurricular must be true or false.'},
                status=status.HTTP_400_BAD_REQUEST
            )

        # ----------- MODEL PREDICTION -----------
        model = get_model()

        # Prepare features in the exact same format as the training CSV
        # The pipeline handles scaling and OneHotEncoding internally
        input_df = pd.DataFrame([{
            'Hours Studied': hours_studied,
            'Previous Scores': previous_scores,
            'Extracurricular Activities': 'Yes' if extracurricular else 'No',
            'Sleep Hours': sleep_hours,
            'Sample Question Papers Practiced': sample_papers
        }])

        prediction = model.predict(input_df)[0]

        return Response({
            'predicted_performance_index': round(float(prediction), 2)
        })

    except KeyError as e:
        return Response(
            {'error': f'Missing required field: {str(e)}'},
            status=status.HTTP_400_BAD_REQUEST
        )

    except FileNotFoundError as e:
        return Response(
            {'error': str(e)},
            status=status.HTTP_503_SERVICE_UNAVAILABLE
        )

    except Exception as e:
        return Response(
            {'error': f'Prediction failed: {str(e)}'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


def predict_page(request):
    return render(request, 'performance/predict.html')


def api_info(request):
    return JsonResponse({
        'message': 'Student Performance ML Prediction API',
        'note': 'All inputs are validated using real-world constraints',
        'web_app': '/app/',
        'endpoints': {
            'predict': {
                'url': '/api/predict/',
                'method': 'POST',
                'required_fields': {
                    'hours_studied': '0–12 hours',
                    'previous_scores': '0–100',
                    'extracurricular': 'boolean',
                    'sleep_hours': '4–10 hours',
                    'sample_papers': '0–20'
                }
            }
        }
    })
