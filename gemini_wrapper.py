"""
gemini_wrapper.py

Optional wrapper to call Google Vertex AI / Gemini-2.5-flash for multimodal emotion classification.

This file provides two modes:
- `is_configured()` returns True if the environment variables / credentials appear available.
- `classify_image_with_gemini(image_path)` sends the image to Gemini and returns a predicted label and confidence.

IMPORTANT: Using Gemini/Vertex AI requires a Google Cloud project, enabled Vertex AI API,
and credentials accessible via `GOOGLE_APPLICATION_CREDENTIALS` environment variable.

If you don't have access to Gemini, use the local classifier (`local_classifier.py`) instead.
"""
import os
from pathlib import Path
import base64
import json

def is_configured():
    # Basic check for Google credentials — not exhaustive.
    return bool(os.environ.get('GOOGLE_APPLICATION_CREDENTIALS'))


def classify_image_with_gemini(image_path: str, project:str=None, location:str='us-central1', endpoint_id: str=None):
    """
    Example approach using Vertex AI Prediction REST API.

    This function is a template showing how to call Vertex AI; you must set
    `GOOGLE_APPLICATION_CREDENTIALS` and provide `endpoint_id` for a Gemini model
    deployed to Vertex AI.

    Returns: (label, confidence) or raises RuntimeError if not configured.
    """
    if not is_configured():
        raise RuntimeError('Gemini is not configured. Set GOOGLE_APPLICATION_CREDENTIALS and deploy a Gemini endpoint.')
    # Minimal example using google-auth and requests
    try:
        from google.auth.transport.requests import Request
        from google.oauth2 import service_account
    except Exception as e:
        raise RuntimeError('Install google-auth: pip install google-auth')

    if endpoint_id is None:
        raise RuntimeError('Provide the Vertex AI endpoint_id where Gemini is deployed.')

    # load credentials
    creds = service_account.Credentials.from_service_account_file(os.environ.get('GOOGLE_APPLICATION_CREDENTIALS'))
    creds.refresh(Request())
    token = creds.token

    with open(image_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')

    # Build the request body — depends on how the deployed model expects input.
    # This is a generic example for an image input; adjust as needed for your endpoint.
    body = {
        'instances': [
            {
                'content': b64,
                'mime_type': 'image/jpeg'
            }
        ]
    }

    import requests
    # Construct endpoint URL — replace <PROJECT> and <LOCATION> or pass project param
    project = project or os.environ.get('GOOGLE_CLOUD_PROJECT')
    if not project:
        raise RuntimeError('Set GOOGLE_CLOUD_PROJECT or pass project param')
    url = f'https://{location}-aiplatform.googleapis.com/v1/projects/{project}/locations/{location}/endpoints/{endpoint_id}:predict'
    headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}
    resp = requests.post(url, headers=headers, data=json.dumps(body))
    if resp.status_code != 200:
        raise RuntimeError(f'Error from Vertex AI: {resp.status_code} {resp.text}')
    data = resp.json()
    # Parsing result depends on your model — here we expect a simple label/confidence in predictions
    try:
        pred = data['predictions'][0]
        label = pred.get('label') or pred.get('displayNames', [None])[0]
        score = pred.get('score') or pred.get('confidence', 0.0)
        return label, float(score)
    except Exception as e:
        raise RuntimeError(f'Unexpected response format: {data}')
