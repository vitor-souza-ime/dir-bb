"""Downloader regression tests. Every generated scan is a synthetic fixture."""
import gzip,hashlib,io,tempfile,unittest,urllib.error,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from real_data import acquire,SOURCES,digest
from test_real_data import fixture_file

class DownloadTests(unittest.TestCase):
    def test_refused_connection_and_invalid_payload_fall_through(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);f=p/'source.gz';fixture_file(f);data=f.read_bytes();md5=hashlib.md5(data).hexdigest()
            sources=[('refused.gz','https://example.invalid/refused',None,'unavailable'),('html.gz','https://example.invalid/html',None,'invalid'),('verified.gz','https://example.invalid/valid',md5,'verified fixture')]
            with patch.dict(SOURCES,{'mit_csail':sources}),patch('urllib.request.urlopen',side_effect=[urllib.error.URLError(ConnectionRefusedError(10061,'refused')),io.BytesIO(b'<html>not a log</html>'),io.BytesIO(data)]) as mock:
                path,meta=acquire('mit_csail',p/'cache')
                self.assertEqual(mock.call_count,3)
                self.assertEqual(path.name,'verified.gz');self.assertTrue(meta['md5_verified']);self.assertEqual(meta['sha256'],digest(f));self.assertEqual(meta['source_url'],sources[-1][1]);self.assertFalse(list((p/'cache').glob('*.part')))
                with patch('urllib.request.urlopen',side_effect=AssertionError('no network')):_,cached=acquire('mit_csail',p/'cache',offline=True)
                self.assertEqual(cached['source_url'],meta['source_url']);self.assertEqual(cached['sha256'],meta['sha256'])
    def test_checksum_failure_and_truncated_gzip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);f=p/'source.gz';fixture_file(f);data=f.read_bytes();sources=[('badmd5.gz','https://example.invalid/md5','0'*32,'invalid'),('truncated.gz','https://example.invalid/truncated',None,'invalid'),('valid.gz','https://example.invalid/good',None,'valid')]
            with patch.dict(SOURCES,{'freiburg_079':sources}),patch('urllib.request.urlopen',side_effect=[io.BytesIO(data),io.BytesIO(data[:-8]),io.BytesIO(data)]):
                path,meta=acquire('freiburg_079',p/'cache');self.assertEqual(path.name,'valid.gz');self.assertFalse(list((p/'cache').glob('*.part')))
    def test_plain_carmen_mirror(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);f=p/'source.gz';fixture_file(f);data=gzip.decompress(f.read_bytes());sources=[('intel.clf','https://example.invalid/intel.clf',None,'plain fixture')]
            with patch.dict(SOURCES,{'intel_lab':sources}),patch('urllib.request.urlopen',return_value=io.BytesIO(data)):
                path,meta=acquire('intel_lab',p/'cache');self.assertEqual(meta['FLASER'],8);self.assertEqual(path.read_bytes(),data)
    def test_all_unavailable_preserves_no_partial_file(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            with patch('urllib.request.urlopen',side_effect=urllib.error.URLError('connection refused')):
                with self.assertRaisesRegex(RuntimeError,'No valid data for mit_csail'):acquire('mit_csail',p)
            self.assertEqual(list(p.iterdir()),[])
    def test_actual_http_transport_on_loopback(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);f=p/'fixture.gz';fixture_file(f);data=f.read_bytes()
            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    if self.path=='/missing':self.send_error(404);return
                    self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
                def log_message(self,*args):pass
            try:server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
            except OSError as e:self.skipTest(f'loopback unavailable: {e}')
            t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
            try:
                root=f'http://127.0.0.1:{server.server_port}'
                sources=[('missing.gz',root+'/missing',None,'HTTP test'),('fixture.gz',root+'/valid',hashlib.md5(data).hexdigest(),'HTTP test')]
                with patch.dict(SOURCES,{'mit_csail':sources}):path,meta=acquire('mit_csail',p/'cache')
                self.assertTrue(meta['md5_verified']);self.assertEqual(path.read_bytes(),data)
            finally:server.shutdown();server.server_close();t.join()
