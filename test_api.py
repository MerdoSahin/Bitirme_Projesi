"""API testi — python test_api.py"""
import json
import urllib.request
from pathlib import Path

test_img = sorted(Path('data/processed/test/real').glob('*.jpg'))[0]
print('Test gorseli:', test_img.name)

boundary = 'boundary12345'
with open(test_img, 'rb') as f:
    img_data = f.read()

header  = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
           f'filename="test.jpg"\r\nContent-Type: image/jpeg\r\n\r\n').encode()
footer  = f'\r\n--{boundary}--\r\n'.encode()
body    = header + img_data + footer

req = urllib.request.Request(
    'http://127.0.0.1:5000/predict',
    data=body,
    headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
    method='POST'
)
with urllib.request.urlopen(req, timeout=30) as r:
    data = json.loads(r.read().decode())

print('Prediction  :', data['prediction'])
print('Confidence  :', data['confidence'])
print('P(Real)     :', data['prob_real'])
print('P(AI)       :', data['prob_ai'])
print('SpatialCAM  :', 'OK' if len(data.get('spatial_cam', '')) > 100 else 'MISSING')
print('FFT         :', 'OK' if len(data.get('fft_b64', '')) > 100 else 'MISSING')
print('Spectrum    :', 'OK' if len(data.get('spectrum_b64', '')) > 100 else 'MISSING')
print('\nAPI calisiyor!')
