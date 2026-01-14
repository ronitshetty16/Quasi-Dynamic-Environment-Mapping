from roboflow import Roboflow
import os
from dotenv import load_dotenv

load_dotenv()

rf = Roboflow(api_key=os.getenv("ROBOFLOW_API_KEY"))
project = rf.workspace("northeastern-3nmlo").project("drawer-mapping-mcw1s")
version = project.version(1)
dataset = version.download("yolov12")