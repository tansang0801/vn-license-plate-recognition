import base64
import io
import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import pytest
from PIL import Image
from scripts.hard_case_review import HardCaseStore, handler_for

@pytest.fixture
def endpoint(tmp_path):
    store=HardCaseStore(tmp_path/'corpus')
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(store))
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    yield f'http://127.0.0.1:{server.server_port}',store
    server.shutdown();server.server_close();thread.join()

def call(url,path,data=None,headers=None):
    body=None if data is None else json.dumps(data).encode()
    req=Request(url+path,data=body,headers={'Content-Type':'application/json',**(headers or {})})
    try:
        with urlopen(req,timeout=5) as r: return r.status,json.loads(r.read())
    except HTTPError as e: return e.code,json.loads(e.read())

def test_import_empty_review_export_gate_and_no_model(endpoint):
    url,store=endpoint
    image=io.BytesIO();Image.new('RGB',(60,40),'white').save(image,format='PNG')
    code,row=call(url,'/api/import',{'name':'fixture.png','data':base64.b64encode(image.getvalue()).decode()})
    assert code==200
    code,state=call(url,'/api/state');assert state['counts']['pending']==1
    assert store.decisions=={}
    assert call(url,'/api/export',{})[0]==400

@pytest.mark.parametrize('headers',[{'Host':'attacker.example'},{'Origin':'https://attacker.example'}, {'Origin':'http://localhost:8501'}])
def test_cross_site_requests_rejected(endpoint,headers):
    url,store=endpoint
    assert call(url,'/api/state',headers=headers)[0]==403
    assert call(url,'/api/export',{},headers)[0]==403
    assert store.decisions=={}

def test_unknown_path_and_bad_upload_rejected(endpoint):
    url,store=endpoint
    assert call(url,'/media/../../private')[0]==404
    assert call(url,'/api/import',{'name':'fake.png','data':'***'})[0]==400
    assert not store.rows
