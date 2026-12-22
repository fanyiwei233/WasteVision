# A fixed test double verifies the contract, never used in production.
import io,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend.app import create_app,preprocess,probabilities
from ml.labels import CLASSES,ZH,ADVICE
class EngineDouble:
    model_name="TEST ONLY"
    def run(self,x):
        assert x.shape==(1,3,224,224) and x.dtype==np.float32
        return dict(class_id=CLASSES[0],category=ZH[0],confidence=.8,suggestion=ADVICE[0],uncertain=False,inference_ms=1.0,model=self.model_name,probabilities={c:(.8 if i==0 else .04) for i,c in enumerate(CLASSES)})
class BackendTest(unittest.TestCase):
    def test_request_history_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            with TestClient(create_app(EngineDouble(),str(Path(tmp)/"test.db"))) as client:
                self.assertTrue(client.get("/health").json()["ready"])
                out=io.BytesIO();Image.new("RGB",(100,150),(100,150,200)).save(out,"JPEG")
                r=client.post("/predict",content=out.getvalue(),headers={"content-type":"image/jpeg"});self.assertEqual(r.status_code,200);self.assertEqual(r.json()["category"],"塑料")
                self.assertEqual(len(client.get("/history").json()),1);self.assertEqual(client.get("/stats").json(),{"塑料":1})
                self.assertEqual(client.post("/predict",content=b"bad",headers={"content-type":"image/jpeg"}).status_code,400)
                self.assertEqual(client.post("/predict",content=b"a",headers={"content-type":"text/plain"}).status_code,415)
    def test_no_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            with TestClient(create_app(db_override=str(Path(tmp)/"test.db"))) as client:
                if not client.get("/health").json()["ready"]:self.assertEqual(client.post("/predict",content=b"x",headers={"content-type":"image/jpeg"}).status_code,503)
    def test_probabilities(self):
        p=probabilities([1000,0,0,0,0,0]);self.assertAlmostEqual(sum(p),1);self.assertEqual(np.argmax(p),0)
        with self.assertRaises(ValueError):probabilities([1,2])
if __name__=="__main__":unittest.main()
