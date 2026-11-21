from fastapi.testclient import TestClient
from web.app import app
from PIL import Image
import io
c=TestClient(app)
assert c.get('/').status_code==200
assert c.get('/health').json()['models']['yolov8_baseline']
assert c.post('/api/compare',content=b'bad').status_code==400
assert c.post('/api/compare?confidence=2',content=b'bad').status_code==400
b=io.BytesIO();Image.new('RGB',(128,128)).save(b,format='PNG')
r=c.post('/api/compare',content=b.getvalue());print(r.status_code)
assert r.status_code==200,r.text
assert len(r.json()['results'])==4
assert all(x.get('image','').startswith('data:image/jpeg;base64,') for x in r.json()['results'])
print('API validation and real inference for all four checkpoints passed')

