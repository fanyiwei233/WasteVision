"""Raw JPEG/PNG inference service. No synthetic results; unavailable model -> HTTP 503."""
import io,os,sqlite3,time,threading,json
from contextlib import asynccontextmanager
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,UnidentifiedImageError
from fastapi import FastAPI,Request,HTTPException
from starlette.concurrency import run_in_threadpool
from ml.labels import CLASSES,ZH,ADVICE,MEAN,STD

MAX_BYTES=8*1024*1024
MAX_PIXELS=25_000_000
THRESHOLD=.60
Image.MAX_IMAGE_PIXELS=MAX_PIXELS

def preprocess(data):
    with Image.open(io.BytesIO(data)) as raw:
        if raw.width*raw.height>MAX_PIXELS:raise ValueError("图像像素过大")
        image=ImageOps.exif_transpose(raw).convert("RGB").resize((224,224),Image.Resampling.BILINEAR)
    x=np.asarray(image,dtype=np.float32)/255.0
    x=(x-np.asarray(MEAN,dtype=np.float32))/np.asarray(STD,dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2,0,1)[None,:,:,:],dtype=np.float32)

def probabilities(logits):
    v=np.asarray(logits,dtype=np.float64).reshape(-1)
    if v.shape!=(6,) or not np.isfinite(v).all():raise ValueError("模型必须返回六个有限 logits")
    exp=np.exp(v-v.max());return exp/exp.sum()

class Engine:
    def __init__(self,path):
        self.path=Path(path);self.lock=threading.Lock();self.model_name=self.path.name
        if not self.path.is_file():raise FileNotFoundError(str(self.path))
        if self.path.suffix==".onnx":
            import onnxruntime as ort
            self.session=ort.InferenceSession(str(self.path),providers=["CPUExecutionProvider"])
            metadata=self.session.get_modelmeta().custom_metadata_map
            if "classes" not in metadata or tuple(json.loads(metadata["classes"]))!=CLASSES:raise ValueError("ONNX 类别元数据缺失或顺序不匹配，请使用 ml.export 导出")
            self.predict=lambda x:self.session.run(None,{self.session.get_inputs()[0].name:x})[0]
        elif self.path.suffix==".pt":
            import torch
            from ml.models import create_model
            self.device=torch.device("cuda" if torch.cuda.is_available() and os.getenv("WASTE_DEVICE","cpu")=="cuda" else "cpu")
            ck=torch.load(self.path,map_location=self.device,weights_only=True)
            if tuple(ck["classes"])!=CLASSES:raise ValueError("模型类别顺序不匹配")
            model=create_model(ck["arch"],False,ck["attention"]).to(self.device);model.load_state_dict(ck["state"]);model.eval()
            def infer(x):
                with torch.inference_mode():return model(torch.from_numpy(x).to(self.device)).cpu().numpy()
            self.predict=infer
        else:raise ValueError("仅支持 ONNX 或训练 checkpoint .pt")
        probabilities(self.predict(np.zeros((1,3,224,224),dtype=np.float32)))
    def run(self,x):
        with self.lock:
            t=time.perf_counter();p=probabilities(self.predict(x));elapsed=(time.perf_counter()-t)*1000
        idx=int(p.argmax()); confidence=float(p[idx])
        return {"class_id":CLASSES[idx],"category":ZH[idx],"confidence":confidence,"suggestion":ADVICE[idx],"uncertain":confidence<THRESHOLD,"inference_ms":round(elapsed,2),"model":self.model_name,"probabilities":{CLASSES[i]:float(p[i]) for i in range(6)}}

def connect(path):
    return sqlite3.connect(path,timeout=10)

def init_db(path):
    with connect(path) as db:db.execute("CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, time TEXT, category TEXT, confidence REAL, inference_ms REAL, model TEXT)")
def insert(path,result):
    with connect(path) as db:db.execute("INSERT INTO scans(time,category,confidence,inference_ms,model) VALUES(?,?,?,?,?)",(datetime.now(timezone.utc).isoformat(),result["category"],result["confidence"],result["inference_ms"],result["model"]))

def create_app(engine_override=None,db_override=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.db=db_override or os.getenv("WASTE_DB","wastevision.db");init_db(app.state.db)
        app.state.engine=engine_override;app.state.error=""
        if app.state.engine is None:
            try:app.state.engine=Engine(os.getenv("WASTE_MODEL","runs/model.onnx"))
            except Exception as e:app.state.error=f"模型不可用：{e}"
        yield
    app=FastAPI(title="WasteVision",version="1.0.0",lifespan=lifespan)
    @app.get("/health")
    def health():
        engine=app.state.engine
        return {"ready":engine is not None,"model":engine.model_name if engine else None,"classes":list(CLASSES),"detail":app.state.error}
    @app.post("/predict")
    async def predict(request:Request):
        if app.state.engine is None:raise HTTPException(503,app.state.error)
        if request.headers.get("content-type","").split(";")[0] not in {"image/jpeg","image/png","image/webp","application/octet-stream"}:raise HTTPException(415,"上传 JPEG/PNG/WebP 图片")
        data=bytearray()
        async for block in request.stream():
            data.extend(block)
            if len(data)>MAX_BYTES:raise HTTPException(413,"图片超过 8 MiB")
        try:x=await run_in_threadpool(preprocess,data)
        except (OSError,ValueError,UnidentifiedImageError,Image.DecompressionBombError):raise HTTPException(400,"无效或过大的图片")
        try:result=await run_in_threadpool(app.state.engine.run,x)
        except Exception:raise HTTPException(500,"模型推理失败，请检查服务日志与权重")
        await run_in_threadpool(insert,app.state.db,result)
        return result
    @app.get("/history")
    def history(limit:int=100):
        limit=min(max(limit,1),500)
        with connect(app.state.db) as db:
            db.row_factory=sqlite3.Row
            return [dict(r) for r in db.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?",(limit,))]
    @app.get("/stats")
    def stats():
        with connect(app.state.db) as db:return {category:n for category,n in db.execute("SELECT category,COUNT(*) FROM scans GROUP BY category")}
    return app
app=create_app()
