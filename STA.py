
import cv2
from ultralytics import YOLO
from collections import deque, defaultdict
import numpy as np

#判斷是否進入區間
def is_inside_polygon(box_xywh, polygon):
    cx, cy, w, h = box_xywh

    pt = (int(cx), int(cy)-int(h)/2)
    polygon = np.array(polygon, dtype=np.int32)

    return cv2.pointPolygonTest(polygon, pt, False) >= 0

#用於保存Frame內容的資料結構
class Frame_info():
    def __init__(self,track_id,name,box,channel):
        self.track_id = track_id
        self.name = name
        self.box = box
        self.channel = channel

class FrameResult:
    def __init__(self, frame_id, infos):
        self.frame_id = frame_id      # 第幾幀
        self.infos = infos            # List[Frame_info]
        
class FrameQueue:
    def __init__(self, maxlen=100):
        self.queue = deque(maxlen=maxlen)
        self.track_index = defaultdict(list)  # track_id -> list of (frame_id, box)

    def push(self, frame_result: FrameResult):
        self.queue.append(frame_result)

        # 建立索引（方便查軌跡）
        for info in frame_result.infos:
            self.track_index[info.track_id].append(
                (frame_result.frame_id, info.box,info.channel)
            )

    def get_track(self, track_id):
        return self.track_index.get(track_id, [])

    def get_latest(self):
        return self.queue[-1] if self.queue else None

    def __len__(self):
        return len(self.queue)

def get_click_position(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        polygon.append((x,y))
        print(f"Clicked at: X={x}, Y={y}")
def get_click_position2(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        polygon2.append((x,y))
        print(f"Clicked at: X={x}, Y={y}")
#設定指定區域
polygon = [(571,71),(204,479),(0,418),(570,50)]
polygon2 = [(589,62),(283,472),(547,476),(614,57)]
polygon3 = [(589,62),(571,71),(204,479),(283,472)]
pts = np.array(polygon, dtype=np.int32)
pts2 = np.array(polygon2, dtype=np.int32)
pts3 = np.array(polygon3, dtype=np.int32)

if __name__=='__main__':
    #RTSP影片串流
    cap  = cv2.VideoCapture(r"C:\Users\User\Downloads\car_waiting.mp4")
    #導入模型
    model = YOLO(r"C:\Users\User\Downloads\yolo11n.pt").cuda(0)
    frame_id = 0
    fq = FrameQueue(maxlen=500)
    
    while True:
        ret, frame = cap.read()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        output = model.track(source=frame, persist=True, verbose=False)
        annotated_frame = output[0].plot()
        cv2.polylines(annotated_frame, [pts], isClosed=True, color=(0,255,0), thickness=2)
        cv2.polylines(annotated_frame, [pts2], isClosed=True, color=(0,255,0), thickness=2)
        cv2.polylines(annotated_frame, [pts3], isClosed=True, color=(255,0,0), thickness=2)
        infos = []
        for i in range(len(output)):
            boxes = output[i].boxes

            for k in range(len(boxes)):
                    cls_id = int(boxes.cls[k])
                    box = boxes.xywh[k]
                    track_id = int(boxes.id[k]) if boxes.id is not None else -1
                    name = output[i].names[cls_id]
                    cx,cy,w,h= box
                    #調整判定高度
                    cv2.circle(annotated_frame, (int(cx), int(cy)+int(h/2)), 5, (0,0,255), -1)
                    
                    track = fq.get_track(track_id)

                    #計算當前車道
                    channel = None
                    if is_inside_polygon(box, polygon):
                        channel = 0
                        # print(f"ID:{track_id}號駕駛位於左側車道")
                    elif is_inside_polygon(box, polygon2):
                        channel = 1
                        # print(f"ID:{track_id}號駕駛位於右側車道")
                    elif is_inside_polygon(box, polygon3):
                        channel = 2
                        # print(f"Frame:{frame_id} ID:{track_id}號駕駛違規跨越雙白線")
                    else:
                        channel = None #尚未進入判斷區間 or 已走出判定區間

                    if track:
                        
                        #取得過往資訊
                        lastFrame,lastPosition,lastChannel = track[-1]
                        if not channel:
                            channel = lastChannel
                        #事件判斷B 違規變換車道
                        if channel==lastChannel:
                            pass
                        else:
                            if lastChannel:
                                if channel:
                                    print(f"Frame:{frame_id} ID:{track_id}號駕駛違規跨越雙白線")

                        #事件判斷C 停留過久
                        if len(track)>300 and cls_id!=11: #20sec 原始影片4 min->240 sec 共3600 frame；3600/240 = 15 frame per sec->300 frame=20*15
                            print(f"Frame:{frame_id} ID:{track_id}號駕駛停留過久")
                    infos.append(Frame_info(track_id, name, box,channel))
        
        fq.push(FrameResult(frame_id, infos.copy()))                       
        cv2.imshow('Window', annotated_frame)

        frame_id+=1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    del fq

    cap.release()
    cv2.destroyAllWindows()
